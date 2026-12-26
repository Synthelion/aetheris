//! Streaming `.aeth` world reader with bounded LRU brick cache and best-first
//! SSE octree LOD cut selection (`LOD5` roots down to `LOD0`).

use crate::aeth::{
    AethManifest, read_aeth_index, read_aeth_manifest, read_pack_exact_at, read_palette_manifest,
};
use crate::brick::{Brick, BrickStorage};
use crate::gi_grid::{CoarseGiVolume, GI_GRID_CELLS, GI_GRID_DIM, f32_to_f16};
use crate::lod::{LodCoord, downsample_2x2x2_bricks};
use crate::world::VoxelWorld;
use aetheris_core::{
    BRICK_SIZE, BRICK_VOLUME, BlockId, BrickCoord, MaterialRegistry, MemoryBudgets,
    split_block_coord,
};
use ahash::{AHashMap, AHashSet};
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, RwLock};

const AETHDELTA_MAGIC: &[u8; 8] = b"AETHDEL1";

enum StreamBackend {
    Disk {
        pack_files: Vec<File>,
        indices: Vec<AHashMap<BrickCoord, (u64, u32)>>,
    },
    Memory {
        levels: Vec<AHashMap<BrickCoord, Arc<Brick>>>,
    },
}

struct CacheEntry {
    brick: Arc<Brick>,
    bytes: usize,
    stamp: u64,
}

#[derive(Copy, Clone, PartialEq)]
struct OrderedF64(f64);

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

struct StreamBacking {
    manifest: AethManifest,
    registry: MaterialRegistry,
    backend: StreamBackend,
}

struct BrickCache {
    cache: AHashMap<LodCoord, CacheEntry>,
    lru_queue: VecDeque<(LodCoord, u64)>,
    access_clock: u64,
    cache_ram_bytes: usize,
    max_ram_bytes: usize,
}

impl BrickCache {
    fn new(max_ram_bytes: usize) -> Self {
        Self {
            cache: AHashMap::new(),
            lru_queue: VecDeque::new(),
            access_clock: 0,
            cache_ram_bytes: 0,
            max_ram_bytes,
        }
    }

    fn evict(&mut self, coord: LodCoord) {
        if let Some(prev) = self.cache.remove(&coord) {
            self.cache_ram_bytes = self.cache_ram_bytes.saturating_sub(prev.bytes);
        }
    }

    fn insert_cached(&mut self, coord: LodCoord, brick: Arc<Brick>) {
        let bytes = brick.memory_bytes();
        while self.cache_ram_bytes + bytes > self.max_ram_bytes
            && let Some((old_coord, old_stamp)) = self.lru_queue.pop_front()
        {
            if let Some(existing) = self.cache.get(&old_coord)
                && existing.stamp == old_stamp
            {
                let freed = existing.bytes;
                self.cache.remove(&old_coord);
                self.cache_ram_bytes = self.cache_ram_bytes.saturating_sub(freed);
            }
        }

        self.access_clock += 1;
        let stamp = self.access_clock;
        if let Some(prev) = self.cache.insert(
            coord,
            CacheEntry {
                brick,
                bytes,
                stamp,
            },
        ) {
            self.cache_ram_bytes = self.cache_ram_bytes.saturating_sub(prev.bytes);
        }
        self.cache_ram_bytes += bytes;
        self.lru_queue.push_back((coord, stamp));
        self.maybe_compact_lru_queue();
    }

    fn maybe_compact_lru_queue(&mut self) {
        if self.lru_queue.len() > self.cache.len().saturating_mul(4) + 1024 {
            let mut fresh = VecDeque::with_capacity(self.cache.len());
            while let Some((c, s)) = self.lru_queue.pop_front() {
                if let Some(entry) = self.cache.get(&c)
                    && entry.stamp == s
                {
                    fresh.push_back((c, s));
                }
            }
            self.lru_queue = fresh;
        }
    }
}

struct EditOverlay {
    edits: Vec<AHashMap<BrickCoord, Arc<Brick>>>,
    edits_ram_bytes: usize,
    octree_children: AHashMap<LodCoord, Vec<LodCoord>>,
    roots: Vec<LodCoord>,
    roots_set: AHashSet<LodCoord>,
}

impl EditOverlay {
    fn insert_edit_brick(&mut self, level: usize, coord: BrickCoord, brick: Arc<Brick>) {
        let new_bytes = brick.memory_bytes();
        if let Some(prev) = self.edits[level].insert(coord, brick) {
            self.edits_ram_bytes = self.edits_ram_bytes.saturating_sub(prev.memory_bytes());
        }
        self.edits_ram_bytes += new_bytes;
    }

    fn ensure_ancestor_chain(&mut self, max_lod: u8, mut node: LodCoord) {
        let max_lod = max_lod.max(5);
        while node.level < max_lod {
            let parent = node.parent();
            let children = self.octree_children.entry(parent).or_default();
            if !children.contains(&node) {
                children.push(node);
                children.sort_unstable_by_key(|c| (c.coord.0.y, c.coord.0.z, c.coord.0.x));
                if self.roots_set.remove(&node)
                    && let Some(pos) = self.roots.iter().position(|&r| r == node)
                {
                    self.roots.swap_remove(pos);
                }
            }
            node = parent;
        }
        if self.roots_set.insert(node) {
            self.roots.push(node);
        }
    }
}

/// Thread-safe cloneable reader handle sharing the immutable archive backing,
/// bounded LRU brick cache, and RwLock-guarded edit overlay with `AethStreamWorld`.
#[derive(Clone)]
pub struct StreamReader {
    backing: Arc<StreamBacking>,
    brick_cache: Arc<Mutex<BrickCache>>,
    overlay: Arc<RwLock<EditOverlay>>,
    edit_epoch: Arc<AtomicU64>,
}

impl StreamReader {
    #[inline]
    pub fn manifest(&self) -> &AethManifest {
        &self.backing.manifest
    }

    #[inline]
    pub fn registry(&self) -> &MaterialRegistry {
        &self.backing.registry
    }

    #[inline]
    pub fn edit_epoch(&self) -> u64 {
        self.edit_epoch.load(AtomicOrdering::Acquire)
    }

    /// Unique pointer identity for the underlying `StreamBacking` allocation.
    #[inline]
    pub fn backing_ptr_id(&self) -> usize {
        Arc::as_ptr(&self.backing) as usize
    }

    #[inline]
    pub fn brick_cache_ram_bytes(&self) -> usize {
        let cache_bytes = self.brick_cache.lock().unwrap().cache_ram_bytes;
        let edits_bytes = self.overlay.read().unwrap().edits_ram_bytes;
        cache_bytes + edits_bytes
    }

    #[inline]
    pub fn has_node(&self, coord: LodCoord) -> bool {
        {
            let overlay = self.overlay.read().unwrap();
            if let Some(edited) = overlay
                .edits
                .get(coord.level as usize)
                .and_then(|m| m.get(&coord.coord))
            {
                return !edited.is_uniform_air();
            }
        }

        match &self.backing.backend {
            StreamBackend::Disk { indices, .. } => indices
                .get(coord.level as usize)
                .is_some_and(|m| m.contains_key(&coord.coord)),
            StreamBackend::Memory { levels } => levels
                .get(coord.level as usize)
                .is_some_and(|m| m.contains_key(&coord.coord)),
        }
    }

    /// Fetch a brick from the edit overlay, bounded LRU cache, or disk/memory backend
    /// without holding any lock across disk I/O or LZ4 decompression.
    pub fn get_brick(&self, coord: LodCoord) -> Option<Arc<Brick>> {
        {
            let overlay = self.overlay.read().unwrap();
            if let Some(edited) = overlay
                .edits
                .get(coord.level as usize)
                .and_then(|m| m.get(&coord.coord))
            {
                return Some(Arc::clone(edited));
            }
        }

        {
            let mut cache_guard = self.brick_cache.lock().unwrap();
            if cache_guard.cache.contains_key(&coord) {
                cache_guard.access_clock += 1;
                let stamp = cache_guard.access_clock;
                let brick = {
                    let entry = cache_guard.cache.get_mut(&coord).unwrap();
                    entry.stamp = stamp;
                    Arc::clone(&entry.brick)
                };
                cache_guard.lru_queue.push_back((coord, stamp));
                cache_guard.maybe_compact_lru_queue();
                return Some(brick);
            }
        }

        let loaded: Arc<Brick> = match &self.backing.backend {
            StreamBackend::Disk {
                pack_files,
                indices,
            } => {
                let &(offset, len) = indices.get(coord.level as usize)?.get(&coord.coord)?;
                let pack_file = pack_files.get(coord.level as usize)?;
                let mut buf = vec![0u8; len as usize];
                read_pack_exact_at(pack_file, offset, &mut buf).ok()?;
                let brick = Brick::decompress_lz4(&buf).ok()?;
                Arc::new(brick)
            }
            StreamBackend::Memory { levels } => {
                Arc::clone(levels.get(coord.level as usize)?.get(&coord.coord)?)
            }
        };

        let mut cache_guard = self.brick_cache.lock().unwrap();
        if cache_guard.cache.contains_key(&coord) {
            cache_guard.access_clock += 1;
            let stamp = cache_guard.access_clock;
            let brick = {
                let entry = cache_guard.cache.get_mut(&coord).unwrap();
                entry.stamp = stamp;
                Arc::clone(&entry.brick)
            };
            cache_guard.lru_queue.push_back((coord, stamp));
            cache_guard.maybe_compact_lru_queue();
            return Some(brick);
        }
        cache_guard.insert_cached(coord, Arc::clone(&loaded));
        Some(loaded)
    }

    /// Fetch the 6 face-adjacent neighbor bricks at the same LOD level in
    /// `[+X, -X, +Y, -Y, +Z, -Z]` order (matching `FACES` / `normal_id = 0..5`).
    pub fn get_neighbors(&self, coord: LodCoord) -> [Option<Arc<Brick>>; 6] {
        const OFFSETS: [(i32, i32, i32); 6] = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ];
        std::array::from_fn(|i| {
            let (dx, dy, dz) = OFFSETS[i];
            let nbr = LodCoord::new(coord.level, coord.coord.checked_offset(dx, dy, dz)?);
            self.get_brick(nbr)
        })
    }
}

/// Optional visibility configuration for `select_visible_lod_cut_with_config`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LodCutConfig {
    pub frustum_planes: Option<[[f32; 4]; 6]>,
    pub camera_forward: Option<Vec3>,
    /// When inside a SkyZone dome (`blend > 0.98`): `Some((floor_y, sky_cutoff_y))`
    pub active_floor_bounds: Option<(f32, f32)>,
}

/// Returns `true` iff `ancestor` is a strict octree ancestor of `descendant` (`ancestor.level > descendant.level`).
#[inline]
pub fn lod_is_ancestor_of(ancestor: LodCoord, descendant: LodCoord) -> bool {
    if ancestor.level <= descendant.level {
        return false;
    }
    let shift = (ancestor.level - descendant.level) as u32;
    if shift >= 31 {
        let scale = 1_i64 << shift;
        return (descendant.coord.0.x as i64).div_euclid(scale) == ancestor.coord.0.x as i64
            && (descendant.coord.0.y as i64).div_euclid(scale) == ancestor.coord.0.y as i64
            && (descendant.coord.0.z as i64).div_euclid(scale) == ancestor.coord.0.z as i64;
    }
    (descendant.coord.0.x >> shift) == ancestor.coord.0.x
        && (descendant.coord.0.y >> shift) == ancestor.coord.0.y
        && (descendant.coord.0.z >> shift) == ancestor.coord.0.z
}

/// Returns `true` iff `a` and `b` represent the same octree volume or one contains the other.
#[inline]
pub fn lod_overlaps(a: LodCoord, b: LodCoord) -> bool {
    a == b || lod_is_ancestor_of(a, b) || lod_is_ancestor_of(b, a)
}

/// Compute the direct child of `ancestor` (`ancestor.level - 1`) that contains `descendant`,
/// returning `None` if `!lod_is_ancestor_of(ancestor, descendant)`.
#[inline]
pub fn lod_direct_child_containing(ancestor: LodCoord, descendant: LodCoord) -> Option<LodCoord> {
    if !lod_is_ancestor_of(ancestor, descendant) {
        return None;
    }
    let shift = (ancestor.level - 1 - descendant.level) as u32;
    if shift >= 31 {
        let scale = 1_i64 << shift;
        return Some(LodCoord::new(
            ancestor.level - 1,
            BrickCoord::new(
                (descendant.coord.0.x as i64).div_euclid(scale) as i32,
                (descendant.coord.0.y as i64).div_euclid(scale) as i32,
                (descendant.coord.0.z as i64).div_euclid(scale) as i32,
            ),
        ));
    }
    Some(LodCoord::new(
        ancestor.level - 1,
        BrickCoord::new(
            descendant.coord.0.x >> shift,
            descendant.coord.0.y >> shift,
            descendant.coord.0.z >> shift,
        ),
    ))
}

/// Streaming voxel world supporting both disk-backed `.aeth` archives and in-memory
/// `VoxelWorld` instances, with a bounded LRU brick cache and SSE LOD selection.
pub struct AethStreamWorld {
    reader: StreamReader,
    dirty_lod_nodes: AHashSet<LodCoord>,
    source_dir: Option<PathBuf>,
    edits_path: Option<PathBuf>,
    prev_refined: AHashSet<LodCoord>,
}

impl AethStreamWorld {
    /// Open a disk-backed `.aeth` archive directory without preloading brick payloads.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let manifest = read_aeth_manifest(&dir.join("manifest.json"))?;
        let palette = read_palette_manifest(&dir.join("palette.json"))?;
        let registry = MaterialRegistry::from_manifest(palette);

        let num_levels = manifest.max_lod as usize + 1;
        let mut pack_files = Vec::with_capacity(num_levels);
        let mut indices = Vec::with_capacity(num_levels);

        for level in 0..=manifest.max_lod {
            let idx_path = dir.join(format!("lod_{level}.aethidx"));
            let pack_path = dir.join(format!("lod_{level}.aethpack"));
            let entries = read_aeth_index(&idx_path)?;
            let pack_file = File::open(&pack_path)
                .map_err(|e| format!("failed to open {}: {e}", pack_path.display()))?;

            let pack_len = pack_file.metadata().map_err(|e| e.to_string())?.len();
            if entries.len() != manifest.lod_counts[level as usize] {
                return Err(format!("brick count mismatch in {}", idx_path.display()));
            }
            let mut map = AHashMap::with_capacity(entries.len());
            for e in entries {
                if e.len == 0
                    || e.offset
                        .checked_add(u64::from(e.len))
                        .is_none_or(|end| end > pack_len)
                {
                    return Err(format!("invalid brick extent in {}", idx_path.display()));
                }
                map.insert(e.coord, (e.offset, e.len));
            }
            pack_files.push(pack_file);
            indices.push(map);
        }

        let (octree_children, roots) = build_octree_links(
            manifest.max_lod,
            |lvl, coord| {
                indices
                    .get(lvl as usize)
                    .is_some_and(|m| m.contains_key(&coord))
            },
            |lvl| indices[lvl as usize].keys().copied().collect(),
        );
        let roots_set: AHashSet<LodCoord> = roots.iter().copied().collect();

        let reader = StreamReader {
            backing: Arc::new(StreamBacking {
                manifest,
                registry,
                backend: StreamBackend::Disk {
                    pack_files,
                    indices,
                },
            }),
            brick_cache: Arc::new(Mutex::new(BrickCache::new(
                MemoryBudgets::detect_host().brick_cache_budget_bytes,
            ))),
            overlay: Arc::new(RwLock::new(EditOverlay {
                edits: vec![AHashMap::new(); 6],
                edits_ram_bytes: 0,
                octree_children,
                roots,
                roots_set,
            })),
            edit_epoch: Arc::new(AtomicU64::new(0)),
        };

        let world = Self {
            reader,
            dirty_lod_nodes: AHashSet::new(),
            source_dir: Some(dir.to_path_buf()),
            edits_path: None,
            prev_refined: AHashSet::new(),
        };

        world.with_edits(dir.join("edits.aethdelta"))
    }

    pub fn with_edits(mut self, path: PathBuf) -> Result<Self, String> {
        if path
            .try_exists()
            .map_err(|e| format!("check {}: {e}", path.display()))?
        {
            self.load_edits_from(&path)?;
        }
        self.edits_path = Some(path);
        Ok(self)
    }

    pub fn edits_path(&self) -> Option<&Path> {
        self.edits_path.as_deref()
    }

    /// Wrap an in-memory `VoxelWorld` and build `LOD1..LOD5` in memory.
    pub fn from_voxel_world(world: VoxelWorld, registry: MaterialRegistry, name: &str) -> Self {
        let mut levels: Vec<AHashMap<BrickCoord, Arc<Brick>>> = vec![AHashMap::new(); 6];
        let mut bounds_min = [i64::MAX; 3];
        let mut bounds_max = [i64::MIN; 3];
        let mut total_blocks = 0u64;
        let mut any_bricks = false;

        for (&coord, brick) in world.bricks() {
            if brick.is_uniform_air() {
                continue;
            }
            any_bricks = true;
            let orig = coord.block_origin();
            for axis in 0..3 {
                bounds_min[axis] = bounds_min[axis].min(orig[axis]);
                bounds_max[axis] = bounds_max[axis].max(orig[axis] + 31);
            }
            total_blocks += count_non_air_in_brick(brick);
            levels[0].insert(coord, Arc::new(brick.clone()));
        }

        if !any_bricks {
            bounds_min = [0, 0, 0];
            bounds_max = [0, 0, 0];
        }

        for level in 1..=5u8 {
            let mut grouped: AHashMap<BrickCoord, [Option<BrickCoord>; 8]> = AHashMap::new();
            for &coord in levels[level as usize - 1].keys() {
                let px = coord.0.x.div_euclid(2);
                let py = coord.0.y.div_euclid(2);
                let pz = coord.0.z.div_euclid(2);
                let parent_coord = BrickCoord::new(px, py, pz);
                let child_idx = (coord.0.x.rem_euclid(2) as usize)
                    | ((coord.0.y.rem_euclid(2) as usize) << 1)
                    | ((coord.0.z.rem_euclid(2) as usize) << 2);
                grouped.entry(parent_coord).or_insert([None; 8])[child_idx] = Some(coord);
            }

            let prev_level = &levels[level as usize - 1];
            let tasks: Vec<(BrickCoord, [Option<BrickCoord>; 8])> = grouped.into_iter().collect();
            let built: Vec<(BrickCoord, Arc<Brick>)> = tasks
                .into_par_iter()
                .filter_map(|(parent_coord, child_coords)| {
                    let child_refs: [Option<&Brick>; 8] = std::array::from_fn(|i| {
                        child_coords[i]
                            .and_then(|c| prev_level.get(&c))
                            .map(|arc| arc.as_ref())
                    });
                    downsample_2x2x2_bricks(&child_refs, &registry)
                        .map(|b| (parent_coord, Arc::new(b)))
                })
                .collect();

            for (coord, arc) in built {
                levels[level as usize].insert(coord, arc);
            }
        }

        let lod_counts = std::array::from_fn(|i| levels[i].len());
        let spawn_pos = if any_bricks
            && (bounds_min[0]..=bounds_max[0]).contains(&0)
            && (bounds_min[2]..=bounds_max[2]).contains(&0)
        {
            [0.0, (bounds_max[1] as f64).min(28.0), 95.0]
        } else {
            [
                0.5 * (bounds_min[0] + bounds_max[0]) as f64,
                bounds_max[1] as f64 + 16.0,
                0.5 * (bounds_min[2] + bounds_max[2]) as f64,
            ]
        };

        let manifest = AethManifest {
            name: name.to_string(),
            bounds_min,
            bounds_max,
            total_blocks,
            max_lod: 5,
            spawn_pos,
            lod_counts,
        };

        let (octree_children, roots) = build_octree_links(
            manifest.max_lod,
            |lvl, coord| {
                levels
                    .get(lvl as usize)
                    .is_some_and(|m| m.contains_key(&coord))
            },
            |lvl| levels[lvl as usize].keys().copied().collect(),
        );
        let roots_set: AHashSet<LodCoord> = roots.iter().copied().collect();

        let reader = StreamReader {
            backing: Arc::new(StreamBacking {
                manifest,
                registry,
                backend: StreamBackend::Memory { levels },
            }),
            brick_cache: Arc::new(Mutex::new(BrickCache::new(
                MemoryBudgets::detect_host().brick_cache_budget_bytes,
            ))),
            overlay: Arc::new(RwLock::new(EditOverlay {
                edits: vec![AHashMap::new(); 6],
                edits_ram_bytes: 0,
                octree_children,
                roots,
                roots_set,
            })),
            edit_epoch: Arc::new(AtomicU64::new(0)),
        };

        Self {
            reader,
            dirty_lod_nodes: AHashSet::new(),
            source_dir: None,
            edits_path: None,
            prev_refined: AHashSet::new(),
        }
    }

    #[inline]
    pub fn clone_reader(&self) -> StreamReader {
        self.reader.clone()
    }

    #[inline]
    pub fn edit_epoch(&self) -> u64 {
        self.reader.edit_epoch()
    }

    #[inline]
    pub fn brick_cache_ram_bytes(&self) -> usize {
        self.reader.brick_cache_ram_bytes()
    }

    #[inline]
    pub fn source_dir(&self) -> Option<&Path> {
        self.source_dir.as_deref()
    }

    #[inline]
    pub fn manifest(&self) -> &AethManifest {
        self.reader.manifest()
    }

    #[inline]
    pub fn registry(&self) -> &MaterialRegistry {
        self.reader.registry()
    }

    #[inline]
    pub fn has_node(&self, coord: LodCoord) -> bool {
        self.reader.has_node(coord)
    }

    /// Fetch a brick from the edit overlay, bounded LRU cache, or disk/memory backend.
    pub fn get_brick(&mut self, coord: LodCoord) -> Option<Arc<Brick>> {
        self.reader.get_brick(coord)
    }

    /// Read a single `LOD0` voxel at 64-bit world block coordinates.
    pub fn get_block(&mut self, x: i64, y: i64, z: i64) -> BlockId {
        let Some((bc, [lx, ly, lz])) = split_block_coord(x, y, z) else {
            return BlockId::AIR;
        };
        self.get_brick(LodCoord::new(0, bc))
            .map_or(BlockId::AIR, |b| b.get(lx, ly, lz))
    }

    /// Set a single `LOD0` voxel and incrementally rebuild dirty LOD ancestors.
    /// Returns the previous `BlockId` at `(x, y, z)`.
    pub fn set_block(&mut self, x: i64, y: i64, z: i64, id: BlockId) -> BlockId {
        let changes = self.apply_block_edits(&[([x, y, z], id)]);
        if let Some(&(_, old_id, _)) = changes.first() {
            old_id
        } else {
            id
        }
    }

    /// Apply a batch of `LOD0` block changes, compacting modified bricks, tracking
    /// boundary face neighbors, and rebuilding `LOD1..LOD5` ancestors once for the batch.
    /// Returns `(pos, old_id, new_id)` for every actually changed block (`old_id != new_id`).
    pub fn apply_block_edits(
        &mut self,
        changes: &[([i64; 3], BlockId)],
    ) -> Vec<([i64; 3], BlockId, BlockId)> {
        if changes.is_empty() {
            return Vec::new();
        }

        type BrickEditList = Vec<([i64; 3], [usize; 3], BlockId)>;
        let mut by_brick: AHashMap<BrickCoord, BrickEditList> = AHashMap::new();
        for &(pos, new_id) in changes {
            let Some((bc, local)) = split_block_coord(pos[0], pos[1], pos[2]) else {
                return Vec::new();
            };
            by_brick.entry(bc).or_default().push((pos, local, new_id));
        }

        let mut applied = Vec::new();
        let mut touched_lod0 = Vec::new();
        let mut boundary_neighbors: AHashSet<BrickCoord> = AHashSet::new();

        for (bc, block_edits) in by_brick {
            let existing = self.get_brick(LodCoord::new(0, bc));
            let mut brick = match existing {
                Some(b) => (*b).clone(),
                None => {
                    if block_edits.iter().all(|(_, _, id)| id.is_air()) {
                        continue;
                    }
                    Brick::new_uniform(BlockId::AIR)
                }
            };

            let mut brick_modified = false;
            for (pos, [lx, ly, lz], new_id) in block_edits {
                let old_id = brick.get(lx, ly, lz);
                if old_id == new_id {
                    continue;
                }
                brick.set(lx, ly, lz, new_id);
                applied.push((pos, old_id, new_id));
                brick_modified = true;

                for (boundary, dx, dy, dz) in [
                    (lx == 0, -1, 0, 0),
                    (lx == 31, 1, 0, 0),
                    (ly == 0, 0, -1, 0),
                    (ly == 31, 0, 1, 0),
                    (lz == 0, 0, 0, -1),
                    (lz == 31, 0, 0, 1),
                ] {
                    if boundary && let Some(nbr) = bc.checked_offset(dx, dy, dz) {
                        boundary_neighbors.insert(nbr);
                    }
                }
            }

            if brick_modified {
                brick.compact();
                self.insert_edit_brick(0, bc, Arc::new(brick));
                touched_lod0.push(bc);
            }
        }

        if !touched_lod0.is_empty() {
            let boundary_vec: Vec<BrickCoord> = boundary_neighbors.into_iter().collect();
            self.rebuild_lod_ancestors(&touched_lod0, &boundary_vec);
            self.reader.edit_epoch.fetch_add(1, AtomicOrdering::Release);
        }

        applied
    }

    /// Fill an inclusive axis-aligned box (normalizing `min..=max` per axis) via `apply_block_edits`.
    pub fn fill_box(
        &mut self,
        min: [i64; 3],
        max: [i64; 3],
        id: BlockId,
    ) -> Vec<([i64; 3], BlockId, BlockId)> {
        let lo = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
        let hi = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];
        if split_block_coord(lo[0], lo[1], lo[2]).is_none()
            || split_block_coord(hi[0], hi[1], hi[2]).is_none()
        {
            return Vec::new();
        }
        let Some(count) =
            (0..3).try_fold(1usize, |n, i| n.checked_mul((hi[i] - lo[i] + 1) as usize))
        else {
            return Vec::new();
        };
        let mut edits = Vec::new();
        if edits.try_reserve_exact(count).is_err() {
            return Vec::new();
        }
        for y in lo[1]..=hi[1] {
            for z in lo[2]..=hi[2] {
                for x in lo[0]..=hi[0] {
                    edits.push(([x, y, z], id));
                }
            }
        }
        self.apply_block_edits(&edits)
    }

    /// Drain all dirty `LodCoord` nodes whose GPU meshes need re-uploading or removal.
    pub fn take_dirty_nodes(&mut self) -> Vec<LodCoord> {
        let mut out: Vec<LodCoord> = self.dirty_lod_nodes.drain().collect();
        out.sort_unstable();
        out
    }

    #[inline]
    pub fn has_dirty_nodes(&self) -> bool {
        !self.dirty_lod_nodes.is_empty()
    }

    #[inline]
    pub fn edited_brick_count(&self) -> usize {
        self.reader
            .overlay
            .read()
            .unwrap()
            .edits
            .iter()
            .map(|m| m.len())
            .sum()
    }

    /// Persist all overlay edits across `LOD0..=LOD5` into a compact LZ4 `.aethdelta` file.
    pub fn save_edits_to(&self, path: &Path) -> Result<usize, String> {
        let overlay = self.reader.overlay.read().unwrap();
        let mut entries: Vec<(u8, BrickCoord, Arc<Brick>)> = Vec::new();
        for (level, level_edits) in overlay.edits.iter().enumerate().take(6) {
            for (&coord, brick) in level_edits {
                entries.push((level as u8, coord, Arc::clone(brick)));
            }
        }
        drop(overlay);
        entries.sort_unstable_by_key(|(lvl, c, _)| (*lvl, c.0.y, c.0.z, c.0.x));

        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        let file = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| format!("stage {}: {e}", path.display()))?;
        let mut writer = BufWriter::new(&file);

        writer
            .write_all(AETHDELTA_MAGIC)
            .map_err(|e| format!("failed writing magic: {e}"))?;
        let count = entries.len() as u32;
        writer
            .write_all(&count.to_le_bytes())
            .map_err(|e| format!("failed writing count: {e}"))?;

        for (level, coord, brick) in &entries {
            let payload = brick.compress_lz4();
            writer
                .write_all(&[*level])
                .map_err(|e| format!("failed writing level: {e}"))?;
            writer
                .write_all(&coord.0.x.to_le_bytes())
                .map_err(|e| format!("failed writing bx: {e}"))?;
            writer
                .write_all(&coord.0.y.to_le_bytes())
                .map_err(|e| format!("failed writing by: {e}"))?;
            writer
                .write_all(&coord.0.z.to_le_bytes())
                .map_err(|e| format!("failed writing bz: {e}"))?;
            writer
                .write_all(&(payload.len() as u32).to_le_bytes())
                .map_err(|e| format!("failed writing payload_len: {e}"))?;
            writer
                .write_all(&payload)
                .map_err(|e| format!("failed writing payload: {e}"))?;
        }

        writer
            .flush()
            .map_err(|e| format!("failed flushing {}: {e}", path.display()))?;
        drop(writer);
        file.as_file()
            .sync_all()
            .map_err(|e| format!("sync {}: {e}", path.display()))?;
        file.persist(path)
            .map_err(|e| format!("replace {}: {e}", path.display()))?;
        #[cfg(unix)]
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| format!("sync {}: {e}", parent.display()))?;
        Ok(entries.len())
    }

    /// Load an `.aethdelta` overlay file, restoring edited bricks, updating octree
    /// reachability links, and marking all affected nodes dirty.
    pub fn load_edits_from(&mut self, path: &Path) -> Result<usize, String> {
        let data = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        if data.len() < 12 {
            return Err(format!("truncated .aethdelta header in {}", path.display()));
        }
        if &data[0..8] != AETHDELTA_MAGIC {
            return Err(format!("invalid .aethdelta magic in {}", path.display()));
        }
        let count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let mut cursor = 12usize;
        if count > (data.len() - 12) / 17 {
            return Err(format!("invalid entry count in {}", path.display()));
        }
        let mut decoded = Vec::with_capacity(count);

        for idx in 0..count {
            if cursor + 17 > data.len() {
                return Err(format!(
                    "truncated .aethdelta entry {idx} header in {}",
                    path.display()
                ));
            }
            let level = data[cursor];
            if level >= 6 {
                return Err(format!("invalid LOD level {level} in {}", path.display()));
            }
            let bx = i32::from_le_bytes(data[cursor + 1..cursor + 5].try_into().unwrap());
            let by = i32::from_le_bytes(data[cursor + 5..cursor + 9].try_into().unwrap());
            let bz = i32::from_le_bytes(data[cursor + 9..cursor + 13].try_into().unwrap());
            let payload_len =
                u32::from_le_bytes(data[cursor + 13..cursor + 17].try_into().unwrap()) as usize;
            cursor += 17;

            if cursor + payload_len > data.len() {
                return Err(format!(
                    "truncated .aethdelta entry {idx} payload in {}",
                    path.display()
                ));
            }
            let brick = Brick::decompress_lz4(&data[cursor..cursor + payload_len])?;
            cursor += payload_len;
            decoded.push((level, BrickCoord::new(bx, by, bz), brick));
        }

        // Invalidate any previously overlaid edits before replacing them.
        let prev_edited: Vec<LodCoord> = {
            let overlay = self.reader.overlay.read().unwrap();
            overlay
                .edits
                .iter()
                .enumerate()
                .flat_map(|(lvl, map)| map.keys().map(move |&c| LodCoord::new(lvl as u8, c)))
                .collect()
        };
        for &lc in &prev_edited {
            self.dirty_lod_nodes.insert(lc);
        }
        self.evict_many_from_cache(&prev_edited);
        {
            let max_lod = self.reader.backing.manifest.max_lod;
            let mut overlay = self.reader.overlay.write().unwrap();
            for map in &mut overlay.edits {
                map.clear();
            }
            overlay.edits_ram_bytes = 0;

            for (level, coord, brick) in decoded {
                let lc = LodCoord::new(level, coord);
                let non_air = !brick.is_uniform_air();
                overlay.insert_edit_brick(level as usize, coord, Arc::new(brick));
                self.dirty_lod_nodes.insert(lc);
                if non_air {
                    overlay.ensure_ancestor_chain(max_lod, lc);
                }
            }
        }
        let edited_after: Vec<LodCoord> = {
            let overlay = self.reader.overlay.read().unwrap();
            overlay
                .edits
                .iter()
                .enumerate()
                .flat_map(|(lvl, map)| map.keys().map(move |&c| LodCoord::new(lvl as u8, c)))
                .collect()
        };
        self.evict_many_from_cache(&edited_after);
        self.reader.edit_epoch.fetch_add(1, AtomicOrdering::Release);

        Ok(count)
    }

    /// Resolve a numeric block ID, material name, Minecraft ID, or common alias
    /// against `self.registry()`.
    pub fn resolve_block_id(&self, name_or_id: &str) -> Option<BlockId> {
        let registry = self.registry();
        let trimmed = name_or_id.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Ok(raw_id) = trimmed.parse::<u16>() {
            return ((raw_id as usize) < registry.len()).then_some(BlockId(raw_id));
        }

        let lower = trimmed.to_ascii_lowercase();
        let short = lower.strip_prefix("minecraft:").unwrap_or(&lower);
        let short_base = short.split('[').next().unwrap_or(short);

        // 1. Exact match against registry material `name` or `mc_state`.
        for mat in registry.iter() {
            let mat_name = mat.name.to_ascii_lowercase();
            let mat_mc = mat.mc_state.to_ascii_lowercase();
            let mat_mc_short = mat_mc.strip_prefix("minecraft:").unwrap_or(&mat_mc);
            let mat_mc_base = mat_mc_short.split('[').next().unwrap_or(mat_mc_short);
            if mat_name == short
                || mat_name == short_base
                || mat_mc == lower
                || mat_mc_base == short_base
            {
                return Some(mat.id);
            }
        }

        // 2. Common builder aliases mapped to built-in canonical names.
        let alias_target: Option<&str> = match short_base {
            "cobble" | "cobblestone" => Some("stone"),
            "stone_brick" | "stone_bricks" | "bricks" | "brick" | "castle" => Some("castle_brick"),
            "marble" | "quartz" | "smooth_quartz" | "quartz_block" => Some("carved_marble"),
            "slate" | "dark_slate" | "roof" | "deepslate" | "deepslate_tiles" => {
                Some("dark_slate_roof")
            }
            "grass_block" => Some("grass"),
            "plank" | "planks" | "oak_plank" | "oak_planks" | "wood" | "timber" => {
                Some("timber_plank")
            }
            "gold" | "gold_block" => Some("gold_trim"),
            "obsidian" => Some("obsidian_trim"),
            "mossy" | "mossy_cobble" | "mossy_cobblestone" => Some("mossy_stone"),
            "sea_lantern" | "crystal" | "cyan" | "crystal_cyan" => Some("crystal_cyan_emissive"),
            "glowstone" | "lantern" | "warm_lantern" | "lantern_warm" => {
                Some("lantern_warm_emissive")
            }
            "leaf" | "oak_leaves" | "foliage" => Some("leaves"),
            _ => None,
        };
        if let Some(target) = alias_target {
            for mat in registry.iter() {
                if mat.name.eq_ignore_ascii_case(target) {
                    return Some(mat.id);
                }
            }
        }

        // 3. Substring fallback across material names and Minecraft states.
        for mat in registry.iter() {
            let mat_name = mat.name.to_ascii_lowercase();
            let mat_mc = mat.mc_state.to_ascii_lowercase();
            if mat_name.contains(short_base) || mat_mc.contains(short_base) {
                return Some(mat.id);
            }
        }

        None
    }

    /// Fetch the 6 face-adjacent neighbor bricks at the same LOD level in
    /// `[+X, -X, +Y, -Y, +Z, -Z]` order (matching `FACES` / `normal_id = 0..5`).
    pub fn get_neighbors(&mut self, coord: LodCoord) -> [Option<Arc<Brick>>; 6] {
        self.reader.get_neighbors(coord)
    }

    /// Top-down best-first LOD cut selection from `LOD5` roots with hysteresis and
    /// strict `<= max_nodes` output bounding.
    pub fn select_visible_lod_cut(
        &mut self,
        camera_pos: DVec3,
        fov_y_rad: f32,
        height_px: u32,
        sse_threshold: f32,
        max_nodes: usize,
    ) -> Vec<LodCoord> {
        self.select_visible_lod_cut_with_config(
            camera_pos,
            fov_y_rad,
            height_px,
            sse_threshold,
            max_nodes,
            LodCutConfig::default(),
        )
    }

    /// Top-down best-first LOD cut selection with optional SkyZone upper-floor cutoff,
    /// buried sub-floor penalty, and view-frustum weighting.
    pub fn select_visible_lod_cut_with_config(
        &mut self,
        camera_pos: DVec3,
        fov_y_rad: f32,
        height_px: u32,
        sse_threshold: f32,
        max_nodes: usize,
        cfg: LodCutConfig,
    ) -> Vec<LodCoord> {
        let mut current_cut: AHashSet<LodCoord>;
        let mut heap: BinaryHeap<(OrderedF64, LodCoord)> = BinaryHeap::new();
        let mut new_refined: AHashSet<LodCoord> = AHashSet::new();

        let proj_scale =
            (height_px.max(1) as f64) / (2.0 * (0.5 * fov_y_rad as f64).tan().max(1e-4));

        {
            let overlay = self.reader.overlay.read().unwrap();
            if max_nodes == 0 || overlay.roots.is_empty() {
                drop(overlay);
                self.prev_refined.clear();
                return Vec::new();
            }

            if overlay.roots.len() >= max_nodes {
                let mut sorted_roots = overlay.roots.clone();
                drop(overlay);
                sorted_roots.sort_by(|a, b| {
                    let a_upper = cfg
                        .active_floor_bounds
                        .is_some_and(|(_, sky_y)| a.world_origin().y >= sky_y as f64);
                    let b_upper = cfg
                        .active_floor_bounds
                        .is_some_and(|(_, sky_y)| b.world_origin().y >= sky_y as f64);
                    a_upper.cmp(&b_upper).then_with(|| {
                        let da = node_distance_sq(*a, camera_pos);
                        let db = node_distance_sq(*b, camera_pos);
                        da.total_cmp(&db)
                    })
                });
                sorted_roots.truncate(max_nodes);
                self.prev_refined.clear();
                return sorted_roots;
            }

            current_cut = overlay.roots.iter().copied().collect();

            for &root in &overlay.roots {
                if root.level > 0 && overlay.octree_children.contains_key(&root) {
                    let sse = compute_effective_sse(root, camera_pos, proj_scale, &cfg);
                    let thresh = if self.prev_refined.contains(&root) {
                        sse_threshold as f64 * 0.82
                    } else {
                        sse_threshold as f64
                    };
                    if sse > 0.0 && sse > thresh {
                        heap.push((OrderedF64(sse), root));
                    }
                }
            }

            while let Some((_, node)) = heap.pop() {
                let Some(children) = overlay.octree_children.get(&node) else {
                    continue;
                };
                let growth = children.len().saturating_sub(1);
                if current_cut.len() + growth > max_nodes {
                    continue;
                }
                if !current_cut.remove(&node) {
                    continue;
                }
                new_refined.insert(node);

                for &child in children {
                    current_cut.insert(child);
                    if child.level > 0 && overlay.octree_children.contains_key(&child) {
                        let child_sse = compute_effective_sse(child, camera_pos, proj_scale, &cfg);
                        let thresh = if self.prev_refined.contains(&child) {
                            sse_threshold as f64 * 0.82
                        } else {
                            sse_threshold as f64
                        };
                        if child_sse > 0.0 && child_sse > thresh {
                            heap.push((OrderedF64(child_sse), child));
                        }
                    }
                }
            }
        }

        self.prev_refined = new_refined;

        let mut out: Vec<LodCoord> = current_cut.into_iter().collect();
        out.sort_by(|a, b| {
            let da = node_distance_sq(*a, camera_pos);
            let db = node_distance_sq(*b, camera_pos);
            da.total_cmp(&db)
                .then_with(|| a.level.cmp(&b.level))
                .then_with(|| a.coord.0.y.cmp(&b.coord.0.y))
                .then_with(|| a.coord.0.z.cmp(&b.coord.0.z))
                .then_with(|| a.coord.0.x.cmp(&b.coord.0.x))
        });
        out
    }

    fn rebuild_lod_ancestors(
        &mut self,
        dirty_lod0: &[BrickCoord],
        dirty_face_neighbors: &[BrickCoord],
    ) {
        let max_lod = self.reader.backing.manifest.max_lod;
        for &bc in dirty_lod0 {
            let lc = LodCoord::new(0, bc);
            self.dirty_lod_nodes.insert(lc);
            self.evict_from_cache(lc);
            if self.has_node(lc) {
                self.reader
                    .overlay
                    .write()
                    .unwrap()
                    .ensure_ancestor_chain(max_lod, lc);
            }
        }
        for &bc in dirty_face_neighbors {
            let lc = LodCoord::new(0, bc);
            self.dirty_lod_nodes.insert(lc);
            self.evict_from_cache(lc);
        }

        let mut dirty_children: Vec<BrickCoord> = dirty_lod0.to_vec();
        for level in 1..=5u8 {
            if dirty_children.is_empty() {
                break;
            }
            let mut parents: AHashSet<BrickCoord> = AHashSet::with_capacity(dirty_children.len());
            for &child_bc in &dirty_children {
                parents.insert(BrickCoord::new(
                    child_bc.0.x.div_euclid(2),
                    child_bc.0.y.div_euclid(2),
                    child_bc.0.z.div_euclid(2),
                ));
            }

            let mut next_dirty = Vec::with_capacity(parents.len());
            for parent_bc in parents {
                let parent_lc = LodCoord::new(level, parent_bc);
                let child_coords = parent_lc.children();
                let child_arcs: [Option<Arc<Brick>>; 8] =
                    std::array::from_fn(|i| self.reader.get_brick(child_coords[i]));
                let child_refs: [Option<&Brick>; 8] =
                    std::array::from_fn(|i| child_arcs[i].as_deref());

                match downsample_2x2x2_bricks(&child_refs, &self.reader.backing.registry) {
                    Some(b) => {
                        self.insert_edit_brick(level as usize, parent_bc, Arc::new(b));
                        self.reader
                            .overlay
                            .write()
                            .unwrap()
                            .ensure_ancestor_chain(max_lod, parent_lc);
                    }
                    None => {
                        self.insert_edit_brick(
                            level as usize,
                            parent_bc,
                            Arc::new(Brick::new_uniform(BlockId::AIR)),
                        );
                    }
                }
                self.dirty_lod_nodes.insert(parent_lc);
                next_dirty.push(parent_bc);
            }

            dirty_children = next_dirty;
        }
    }

    fn evict_from_cache(&mut self, coord: LodCoord) {
        self.reader.brick_cache.lock().unwrap().evict(coord);
    }

    fn evict_many_from_cache(&mut self, coords: &[LodCoord]) {
        if coords.is_empty() {
            return;
        }
        let mut cache = self.reader.brick_cache.lock().unwrap();
        for &c in coords {
            cache.evict(c);
        }
    }

    fn insert_edit_brick(&mut self, level: usize, coord: BrickCoord, brick: Arc<Brick>) {
        self.reader
            .overlay
            .write()
            .unwrap()
            .insert_edit_brick(level, coord, brick);
        self.evict_from_cache(LodCoord::new(level as u8, coord));
    }
}

fn build_octree_links<FHas, FKeys>(
    max_lod: u8,
    has_node: FHas,
    level_keys: FKeys,
) -> (AHashMap<LodCoord, Vec<LodCoord>>, Vec<LodCoord>)
where
    FHas: Fn(u8, BrickCoord) -> bool,
    FKeys: Fn(u8) -> Vec<BrickCoord>,
{
    let mut octree_children: AHashMap<LodCoord, Vec<LodCoord>> = AHashMap::new();
    let mut roots: Vec<LodCoord> = Vec::new();

    for level in 0..max_lod {
        for coord in level_keys(level) {
            let node = LodCoord::new(level, coord);
            let parent = node.parent();
            if has_node(parent.level, parent.coord) {
                octree_children.entry(parent).or_default().push(node);
            } else {
                roots.push(node);
            }
        }
    }

    for coord in level_keys(max_lod) {
        roots.push(LodCoord::new(max_lod, coord));
    }

    for children in octree_children.values_mut() {
        children.sort_unstable_by_key(|c| (c.coord.0.y, c.coord.0.z, c.coord.0.x));
    }
    roots.sort_unstable_by_key(|c| (c.level, c.coord.0.y, c.coord.0.z, c.coord.0.x));

    (octree_children, roots)
}

#[inline]
fn node_distance_sq(node: LodCoord, camera_pos: DVec3) -> f64 {
    let min = node.world_origin();
    let max = min + DVec3::splat(node.brick_world_size());
    let closest = camera_pos.clamp(min, max);
    camera_pos.distance_squared(closest)
}

#[inline]
fn aabb_in_frustum_planes(planes: &[[f32; 4]; 6], center: Vec3, half_extent: Vec3) -> bool {
    for p in planes {
        let n = Vec3::new(p[0], p[1], p[2]);
        let r = n.x.abs() * half_extent.x + n.y.abs() * half_extent.y + n.z.abs() * half_extent.z;
        if n.dot(center) + p[3] + r < 0.0 {
            return false;
        }
    }
    true
}

#[inline]
fn compute_effective_sse(
    node: LodCoord,
    camera_pos: DVec3,
    proj_scale: f64,
    cfg: &LodCutConfig,
) -> f64 {
    let origin = node.world_origin();
    let size = node.brick_world_size();
    if let Some((_, sky_cutoff_y)) = cfg.active_floor_bounds
        && origin.y >= sky_cutoff_y as f64
    {
        return 0.0;
    }

    let dist_sq = node_distance_sq(node, camera_pos);
    let dist = dist_sq.sqrt().max(1.0);
    let mut sse = (node.voxel_scale() as f64 / dist) * proj_scale;

    if let Some((floor_y, _)) = cfg.active_floor_bounds
        && origin.y + size <= (floor_y - 64.0) as f64
    {
        sse *= 0.20;
    }

    if let Some(planes) = cfg.frustum_planes.as_ref() {
        let half = (size * 0.5) as f32;
        let rel_origin = origin - camera_pos;
        let center = Vec3::new(
            rel_origin.x as f32 + half,
            rel_origin.y as f32 + half,
            rel_origin.z as f32 + half,
        );
        let expanded_half = Vec3::splat(half + (size as f32) * 0.35);
        let near_cam = dist_sq <= (size * 0.5).powi(2);
        if !near_cam && !aabb_in_frustum_planes(planes, center, expanded_half) {
            sse *= 0.30;
        }
    }

    sse
}

#[inline]
fn gi_cell_idx(x: usize, y: usize, z: usize) -> usize {
    x + GI_GRID_DIM * (y + GI_GRID_DIM * z)
}

#[inline]
fn gi_norm_f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn sample_cached_gi_lod_voxel(
    brick_cache: &AHashMap<BrickCoord, Option<Arc<Brick>>>,
    world_pos: DVec3,
    voxel_scale: f64,
) -> BlockId {
    let vx = (world_pos.x / voxel_scale).floor() as i64;
    let vy = (world_pos.y / voxel_scale).floor() as i64;
    let vz = (world_pos.z / voxel_scale).floor() as i64;

    let size = BRICK_SIZE as i64;
    let bc = BrickCoord::new(
        vx.div_euclid(size) as i32,
        vy.div_euclid(size) as i32,
        vz.div_euclid(size) as i32,
    );
    let Some(Some(brick)) = brick_cache.get(&bc) else {
        return BlockId::AIR;
    };

    let lx = vx.rem_euclid(size) as usize;
    let ly = vy.rem_euclid(size) as usize;
    let lz = vz.rem_euclid(size) as usize;
    brick.get(lx, ly, lz)
}

/// Build a world-snapped `64^3` coarse GI radiance + albedo/occupancy volume using a thread-safe
/// `StreamReader` so GI rebuilds can execute completely off the render thread.
pub fn build_coarse_gi_volume_with_reader(
    reader: &StreamReader,
    center_world: DVec3,
    span_m: f32,
) -> CoarseGiVolume {
    let span = span_m.max(1.0);
    let span_f64 = span as f64;
    let cell_size = span_f64 / GI_GRID_DIM as f64;

    let raw_origin = center_world - DVec3::splat(span_f64 * 0.5);
    let origin_world = DVec3::new(
        (raw_origin.x / cell_size).floor() * cell_size,
        (raw_origin.y / cell_size).floor() * cell_size,
        (raw_origin.z / cell_size).floor() * cell_size,
    );

    let max_lod = reader.manifest().max_lod as i32;
    let lod = ((cell_size * 0.5).max(1.0).log2().floor() as i32).clamp(0, max_lod) as u8;
    let voxel_scale = (1u64 << lod) as f64;
    let samples_per_axis = ((cell_size / voxel_scale).round() as usize).clamp(1, 4);
    let sub_step = cell_size / samples_per_axis as f64;
    let total_sub = (samples_per_axis * samples_per_axis * samples_per_axis) as f32;

    let size_i64 = BRICK_SIZE as i64;
    let vx0 = (origin_world.x / voxel_scale).floor() as i64;
    let vy0 = (origin_world.y / voxel_scale).floor() as i64;
    let vz0 = (origin_world.z / voxel_scale).floor() as i64;
    let vx1 = ((origin_world.x + span_f64) / voxel_scale).floor() as i64;
    let vy1 = ((origin_world.y + span_f64) / voxel_scale).floor() as i64;
    let vz1 = ((origin_world.z + span_f64) / voxel_scale).floor() as i64;

    let bx0 = vx0.div_euclid(size_i64) as i32;
    let by0 = vy0.div_euclid(size_i64) as i32;
    let bz0 = vz0.div_euclid(size_i64) as i32;
    let bx1 = vx1.div_euclid(size_i64) as i32;
    let by1 = vy1.div_euclid(size_i64) as i32;
    let bz1 = vz1.div_euclid(size_i64) as i32;

    let mut brick_cache: AHashMap<BrickCoord, Option<Arc<Brick>>> = AHashMap::new();
    for bz in bz0..=bz1 {
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                let bc = BrickCoord::new(bx, by, bz);
                brick_cache.insert(bc, reader.get_brick(LodCoord::new(lod, bc)));
            }
        }
    }

    let registry = reader.registry();
    let mut albedo_occ_rgba8 = vec![[0u8; 4]; GI_GRID_CELLS];
    let mut occ_grid = vec![0.0_f32; GI_GRID_CELLS];
    let mut albedo_grid = vec![[0.0_f32; 3]; GI_GRID_CELLS];
    let mut emissive_grid = vec![[0.0_f32; 3]; GI_GRID_CELLS];

    for gz in 0..GI_GRID_DIM {
        let cell_z = origin_world.z + gz as f64 * cell_size;
        for gy in 0..GI_GRID_DIM {
            let cell_y = origin_world.y + gy as f64 * cell_size;
            for gx in 0..GI_GRID_DIM {
                let cell_x = origin_world.x + gx as f64 * cell_size;

                let mut occ_sum = 0.0_f32;
                let mut albedo_weight = 0.0_f32;
                let mut albedo_sum = [0.0_f32; 3];
                let mut emissive_sum = [0.0_f32; 3];
                let mut emissive_max = [0.0_f32; 3];

                for sz in 0..samples_per_axis {
                    let pz = cell_z + (sz as f64 + 0.5) * sub_step;
                    for sy in 0..samples_per_axis {
                        let py = cell_y + (sy as f64 + 0.5) * sub_step;
                        for sx in 0..samples_per_axis {
                            let px = cell_x + (sx as f64 + 0.5) * sub_step;
                            let bid = sample_cached_gi_lod_voxel(
                                &brick_cache,
                                DVec3::new(px, py, pz),
                                voxel_scale,
                            );
                            if bid.is_air() {
                                continue;
                            }
                            let mat = registry.get(bid);
                            let occ_w = if mat.is_opaque {
                                1.0
                            } else if mat.is_water {
                                0.25
                            } else {
                                0.35
                            };
                            occ_sum += occ_w;
                            albedo_weight += occ_w;
                            for c in 0..3 {
                                albedo_sum[c] += mat.base_color[c] * occ_w;
                                emissive_sum[c] += mat.emissive[c];
                                if mat.emissive[c] > emissive_max[c] {
                                    emissive_max[c] = mat.emissive[c];
                                }
                            }
                        }
                    }
                }

                let idx = gi_cell_idx(gx, gy, gz);
                let occ = (occ_sum / total_sub).clamp(0.0, 1.0);
                let albedo = if albedo_weight > 0.0 {
                    [
                        albedo_sum[0] / albedo_weight,
                        albedo_sum[1] / albedo_weight,
                        albedo_sum[2] / albedo_weight,
                    ]
                } else {
                    [0.0; 3]
                };
                let emissive = [
                    0.5 * emissive_max[0] + 0.5 * (emissive_sum[0] / total_sub),
                    0.5 * emissive_max[1] + 0.5 * (emissive_sum[1] / total_sub),
                    0.5 * emissive_max[2] + 0.5 * (emissive_sum[2] / total_sub),
                ];

                occ_grid[idx] = occ;
                albedo_grid[idx] = albedo;
                emissive_grid[idx] = emissive;
                albedo_occ_rgba8[idx] = [
                    gi_norm_f32_to_u8(albedo[0]),
                    gi_norm_f32_to_u8(albedo[1]),
                    gi_norm_f32_to_u8(albedo[2]),
                    gi_norm_f32_to_u8(occ),
                ];
            }
        }
    }

    let mut sky_vis = vec![0.0_f32; GI_GRID_CELLS];
    for gz in 0..GI_GRID_DIM {
        for gx in 0..GI_GRID_DIM {
            let mut vis = 1.0_f32;
            for gy in (0..GI_GRID_DIM).rev() {
                let idx = gi_cell_idx(gx, gy, gz);
                let occ = occ_grid[idx];
                vis *= 1.0 - occ * 0.72;
                sky_vis[idx] = vis;
            }
        }
    }

    let mut sky_tmp = sky_vis.clone();
    for _ in 0..2 {
        for gz in 0..GI_GRID_DIM {
            for gy in 0..GI_GRID_DIM {
                for gx in 0..GI_GRID_DIM {
                    let idx = gi_cell_idx(gx, gy, gz);
                    let occ = occ_grid[idx];
                    let mut nbr_sum = 0.0_f32;
                    let mut nbr_cnt = 0.0_f32;
                    if gx > 0 {
                        nbr_sum += sky_vis[gi_cell_idx(gx - 1, gy, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gx + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[gi_cell_idx(gx + 1, gy, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gy > 0 {
                        nbr_sum += sky_vis[gi_cell_idx(gx, gy - 1, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gy + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[gi_cell_idx(gx, gy + 1, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gz > 0 {
                        nbr_sum += sky_vis[gi_cell_idx(gx, gy, gz - 1)];
                        nbr_cnt += 1.0;
                    }
                    if gz + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[gi_cell_idx(gx, gy, gz + 1)];
                        nbr_cnt += 1.0;
                    }
                    let spilled = (nbr_sum / nbr_cnt) * 0.68 * (1.0 - occ * 0.85);
                    sky_tmp[idx] = sky_vis[idx].max(spilled);
                }
            }
        }
        std::mem::swap(&mut sky_vis, &mut sky_tmp);
    }

    const SKY_AMBIENT: [f32; 3] = [0.22, 0.34, 0.52];
    let mut rad_a = vec![[0.0_f32; 3]; GI_GRID_CELLS];
    for idx in 0..GI_GRID_CELLS {
        let occ = occ_grid[idx];
        let sv = sky_vis[idx];
        let alb = albedo_grid[idx];
        let emi = emissive_grid[idx];
        for c in 0..3 {
            let surf_sky = alb[c] * sv * SKY_AMBIENT[c] * 0.45 * occ;
            let air_sky = sv * SKY_AMBIENT[c] * 0.20 * (1.0 - occ);
            rad_a[idx][c] = emi[c] + surf_sky + air_sky;
        }
    }

    let mut rad_b = rad_a.clone();
    for _ in 0..2 {
        for gz in 0..GI_GRID_DIM {
            for gy in 0..GI_GRID_DIM {
                for gx in 0..GI_GRID_DIM {
                    let idx = gi_cell_idx(gx, gy, gz);
                    let occ = occ_grid[idx];
                    let atten = 0.55 * (1.0 - occ * 0.65);
                    let mut nbr = [0.0_f32; 3];
                    let mut cnt = 0.0_f32;
                    let mut add_nbr = |nx: usize, ny: usize, nz: usize| {
                        let n = rad_a[gi_cell_idx(nx, ny, nz)];
                        nbr[0] += n[0];
                        nbr[1] += n[1];
                        nbr[2] += n[2];
                        cnt += 1.0;
                    };
                    if gx > 0 {
                        add_nbr(gx - 1, gy, gz);
                    }
                    if gx + 1 < GI_GRID_DIM {
                        add_nbr(gx + 1, gy, gz);
                    }
                    if gy > 0 {
                        add_nbr(gx, gy - 1, gz);
                    }
                    if gy + 1 < GI_GRID_DIM {
                        add_nbr(gx, gy + 1, gz);
                    }
                    if gz > 0 {
                        add_nbr(gx, gy, gz - 1);
                    }
                    if gz + 1 < GI_GRID_DIM {
                        add_nbr(gx, gy, gz + 1);
                    }
                    for c in 0..3 {
                        let spill = (nbr[c] / cnt) * atten;
                        rad_b[idx][c] = rad_a[idx][c].max(spill);
                    }
                }
            }
        }
        std::mem::swap(&mut rad_a, &mut rad_b);
    }

    let mut radiance_rgba16f = Vec::with_capacity(GI_GRID_CELLS);
    for idx in 0..GI_GRID_CELLS {
        let r = rad_a[idx];
        let a = sky_vis[idx].clamp(0.0, 1.0);
        radiance_rgba16f.push([
            f32_to_f16(r[0].clamp(0.0, 65504.0)),
            f32_to_f16(r[1].clamp(0.0, 65504.0)),
            f32_to_f16(r[2].clamp(0.0, 65504.0)),
            f32_to_f16(a),
        ]);
    }

    CoarseGiVolume {
        origin_world,
        span_m: span,
        radiance_rgba16f,
        albedo_occ_rgba8,
    }
}

fn count_non_air_in_brick(brick: &Brick) -> u64 {
    match brick.storage {
        BrickStorage::Uniform(b) => {
            if b.is_air() {
                0
            } else {
                BRICK_VOLUME as u64
            }
        }
        BrickStorage::Paletted { .. } => {
            let mut count = 0u64;
            for y in 0..32 {
                for z in 0..32 {
                    for x in 0..32 {
                        if !brick.get(x, y, z).is_air() {
                            count += 1;
                        }
                    }
                }
            }
            count
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aetheris_core::BlockId;

    #[test]
    fn in_memory_stream_world_lod_cut_and_neighbors() {
        let mut world = VoxelWorld::new();
        world.fill_box([0, 0, 0], [63, 63, 63], BlockId::CASTLE_BRICK);
        world.compact_all();

        let mut stream =
            AethStreamWorld::from_voxel_world(world, MaterialRegistry::new(), "test_cube");
        assert!(stream.has_node(LodCoord::new(0, BrickCoord::new(0, 0, 0))));
        assert!(stream.has_node(LodCoord::new(5, BrickCoord::new(0, 0, 0))));

        let cut = stream.select_visible_lod_cut(
            DVec3::new(16.0, 16.0, 16.0),
            60.0_f32.to_radians(),
            1080,
            2.0,
            64,
        );
        assert!(!cut.is_empty());
        assert!(cut.len() <= 64);
        assert!(cut.iter().any(|c| c.level == 0));

        let nbrs = stream.get_neighbors(LodCoord::new(0, BrickCoord::new(0, 0, 0)));
        assert!(nbrs[0].is_some()); // +X: (1, 0, 0)
        assert!(nbrs[1].is_none()); // -X: (-1, 0, 0)
        assert!(nbrs[2].is_some()); // +Y: (0, 1, 0)
        assert!(nbrs[4].is_some()); // +Z: (0, 0, 1)
        assert!(stream.brick_cache_ram_bytes() > 0);
    }

    #[test]
    fn set_block_fill_box_across_boundary_rebuilds_lod_and_dirty_nodes() {
        let mut world = VoxelWorld::new();
        world.fill_box([0, 0, 0], [31, 31, 31], BlockId::STONE);
        world.compact_all();
        let mut stream =
            AethStreamWorld::from_voxel_world(world, MaterialRegistry::new(), "boundary_test");

        // Place a high-salience 2x2x2 patch straddling x=31 and x=32 (bricks (0,0,0) and (1,0,0))
        let changes = stream.fill_box([31, 4, 4], [32, 5, 5], BlockId::GOLD_TRIM);
        assert_eq!(changes.len(), 8);
        assert!(stream.has_dirty_nodes());

        assert_eq!(stream.get_block(31, 4, 4), BlockId::GOLD_TRIM);
        assert_eq!(stream.get_block(32, 5, 5), BlockId::GOLD_TRIM);
        assert_eq!(stream.get_block(30, 4, 4), BlockId::STONE);

        // LOD0 bricks (0,0,0) and (1,0,0) plus ancestors LOD1..LOD5 must be marked dirty.
        let dirty = stream.take_dirty_nodes();
        assert!(!stream.has_dirty_nodes());
        assert!(dirty.contains(&LodCoord::new(0, BrickCoord::new(0, 0, 0))));
        assert!(dirty.contains(&LodCoord::new(0, BrickCoord::new(1, 0, 0))));
        for level in 1..=5u8 {
            assert!(dirty.contains(&LodCoord::new(level, BrickCoord::new(0, 0, 0))));
        }

        // Verify LOD1 downsampled brick reflects the newly created gold in child slot 1 (brick (1,0,0))
        let lod1 = stream
            .get_brick(LodCoord::new(1, BrickCoord::new(0, 0, 0)))
            .expect("LOD1 parent brick should exist");
        assert_eq!(lod1.get(16, 2, 2), BlockId::GOLD_TRIM);

        // Touching x=31 boundary also invalidates neighbor (1,0,0); touching x=0 invalidates (-1,0,0)
        let old = stream.set_block(0, 10, 10, BlockId::CARVED_MARBLE);
        assert_eq!(old, BlockId::STONE);
        let dirty2 = stream.take_dirty_nodes();
        assert!(dirty2.contains(&LodCoord::new(0, BrickCoord::new(-1, 0, 0))));

        // Deleting brick (1,0,0) blocks back to AIR hides has_node while still reporting dirty
        let cleared = stream.fill_box([32, 4, 4], [32, 5, 5], BlockId::AIR);
        assert_eq!(cleared.len(), 4);
        assert!(!stream.has_node(LodCoord::new(0, BrickCoord::new(1, 0, 0))));
        let dirty3 = stream.take_dirty_nodes();
        assert!(dirty3.contains(&LodCoord::new(0, BrickCoord::new(1, 0, 0))));
    }

    #[test]
    fn grid_edges_do_not_wrap_or_partially_apply_edits() {
        let mut world =
            AethStreamWorld::from_voxel_world(VoxelWorld::new(), MaterialRegistry::new(), "edge");
        let min = i64::from(i32::MIN) * 32;
        let max = i64::from(i32::MAX) * 32 + 31;
        for x in [min, max] {
            world.set_block(x, x, x, BlockId::STONE);
            assert_eq!(world.get_block(x, x, x), BlockId::STONE);
        }
        let changes = world.apply_block_edits(&[
            ([0, 0, 0], BlockId::STONE),
            ([max + 1, min, min], BlockId::AIR),
        ]);
        assert!(changes.is_empty());
        assert_eq!(world.get_block(0, 0, 0), BlockId::AIR);
        assert_eq!(world.get_block(min, min, min), BlockId::STONE);
        assert_eq!(world.get_block(min - 1, max, max), BlockId::AIR);
    }

    #[test]
    fn memory_world_reopens_its_own_atomic_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("flat.aethdelta");
        let open = || {
            AethStreamWorld::from_voxel_world(VoxelWorld::new(), MaterialRegistry::new(), "flat")
                .with_edits(path.clone())
                .unwrap()
        };
        let mut world = open();
        world.set_block(1, 4, 2, BlockId::GOLD_TRIM);
        world.save_edits_to(world.edits_path().unwrap()).unwrap();
        let previous = dir.path().join("previous");
        fs::hard_link(&path, &previous).unwrap();
        world.set_block(1, 4, 2, BlockId::STONE);
        world.save_edits_to(&path).unwrap();
        assert_eq!(open().get_block(1, 4, 2), BlockId::STONE);
        world.load_edits_from(&previous).unwrap();
        assert_eq!(world.get_block(1, 4, 2), BlockId::GOLD_TRIM);
    }

    #[test]
    fn aethdelta_save_and_load_roundtrip_including_open_autoload() {
        let mut world = VoxelWorld::new();
        world.fill_box([0, 0, 0], [15, 15, 15], BlockId::CASTLE_BRICK);
        world.compact_all();
        let mut stream =
            AethStreamWorld::from_voxel_world(world.clone(), MaterialRegistry::new(), "delta_test");

        stream.set_block(40, 10, 20, BlockId::CRYSTAL_CYAN);
        stream.set_block(4, 4, 4, BlockId::AIR);
        let expected_edited = stream.edited_brick_count();
        assert!(expected_edited >= 6);

        let dir = std::env::temp_dir().join(format!(
            "aetheris_delta_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let delta_path = dir.join("edits.aethdelta");

        let saved_count = stream.save_edits_to(&delta_path).unwrap();
        assert_eq!(saved_count, expected_edited);

        // Round-trip into a fresh in-memory world
        let mut stream2 =
            AethStreamWorld::from_voxel_world(world, MaterialRegistry::new(), "delta_test");
        let loaded_count = stream2.load_edits_from(&delta_path).unwrap();
        assert_eq!(loaded_count, saved_count);
        assert_eq!(stream2.get_block(40, 10, 20), BlockId::CRYSTAL_CYAN);
        assert_eq!(stream2.get_block(4, 4, 4), BlockId::AIR);
        assert_eq!(stream2.get_block(0, 0, 0), BlockId::CASTLE_BRICK);
        assert!(stream2.has_dirty_nodes());

        // Also test AethStreamWorld::open auto-loading edits.aethdelta and setting source_dir
        let registry = MaterialRegistry::new();
        for lvl in 0..=5u8 {
            crate::aeth::write_aeth_index(&dir.join(format!("lod_{lvl}.aethidx")), &[]).unwrap();
            File::create(dir.join(format!("lod_{lvl}.aethpack"))).unwrap();
        }
        crate::aeth::write_palette_manifest(&dir.join("palette.json"), &registry.to_manifest())
            .unwrap();
        crate::aeth::write_aeth_manifest(
            &dir.join("manifest.json"),
            &AethManifest {
                name: "disk_delta_test".to_string(),
                bounds_min: [0, 0, 0],
                bounds_max: [63, 63, 63],
                total_blocks: 0,
                max_lod: 5,
                spawn_pos: [0.0, 20.0, 0.0],
                lod_counts: [0; 6],
            },
        )
        .unwrap();

        let mut opened = AethStreamWorld::open(&dir).unwrap();
        assert_eq!(opened.source_dir(), Some(dir.as_path()));
        assert_eq!(opened.get_block(40, 10, 20), BlockId::CRYSTAL_CYAN);
        assert!(opened.has_node(LodCoord::new(0, BrickCoord::new(1, 0, 0))));

        let cut = opened.select_visible_lod_cut(
            DVec3::new(40.0, 10.0, 20.0),
            60.0_f32.to_radians(),
            1080,
            2.0,
            64,
        );
        assert!(cut.contains(&LodCoord::new(0, BrickCoord::new(1, 0, 0))));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_block_id_handles_numbers_names_aliases() {
        let stream = AethStreamWorld::from_voxel_world(
            VoxelWorld::new(),
            MaterialRegistry::new(),
            "palette_test",
        );
        assert_eq!(stream.resolve_block_id("0"), Some(BlockId::AIR));
        assert_eq!(stream.resolve_block_id("2"), Some(BlockId::CASTLE_BRICK));
        assert_eq!(stream.resolve_block_id("9999"), None);
        assert_eq!(
            stream.resolve_block_id("minecraft:stone"),
            Some(BlockId::STONE)
        );
        assert_eq!(stream.resolve_block_id("cobble"), Some(BlockId::STONE));
        assert_eq!(
            stream.resolve_block_id("stone_brick"),
            Some(BlockId::CASTLE_BRICK)
        );
        assert_eq!(
            stream.resolve_block_id("bricks"),
            Some(BlockId::CASTLE_BRICK)
        );
        assert_eq!(
            stream.resolve_block_id("marble"),
            Some(BlockId::CARVED_MARBLE)
        );
        assert_eq!(
            stream.resolve_block_id("quartz"),
            Some(BlockId::CARVED_MARBLE)
        );
        assert_eq!(stream.resolve_block_id("gold"), Some(BlockId::GOLD_TRIM));
        assert_eq!(
            stream.resolve_block_id("sea_lantern"),
            Some(BlockId::CRYSTAL_CYAN)
        );
        assert_eq!(
            stream.resolve_block_id("glowstone"),
            Some(BlockId::LANTERN_WARM)
        );
        assert_eq!(stream.resolve_block_id("water"), Some(BlockId::WATER));
        assert_eq!(stream.resolve_block_id("air"), Some(BlockId::AIR));
        assert_eq!(
            stream.resolve_block_id("oak_planks"),
            Some(BlockId::TIMBER_PLANK)
        );
        assert_eq!(stream.resolve_block_id("wood"), Some(BlockId::TIMBER_PLANK));
        assert_eq!(stream.resolve_block_id("grass"), Some(BlockId::GRASS));
        assert_eq!(stream.resolve_block_id("glass"), Some(BlockId::GLASS));
        assert_eq!(stream.resolve_block_id("unknown_material_xyz"), None);
    }

    #[test]
    fn lod_overlap_and_direct_child_handle_negative_coords() {
        let leaf = LodCoord::new(0, BrickCoord::new(-17, -2, -1));
        let mut anc = leaf;
        for lvl in 1..=5u8 {
            anc = anc.parent();
            assert_eq!(anc.level, lvl);
            assert!(lod_is_ancestor_of(anc, leaf));
            assert!(lod_overlaps(anc, leaf));
            assert!(lod_overlaps(leaf, anc));
            assert!(!lod_is_ancestor_of(leaf, anc));
        }

        let lod5 = anc;
        assert_eq!(
            lod_direct_child_containing(lod5, leaf),
            Some(LodCoord::new(4, BrickCoord::new(-2, -1, -1)))
        );
        assert_eq!(lod_direct_child_containing(leaf, lod5), None);

        let sibling = LodCoord::new(0, BrickCoord::new(-16, -2, -1));
        assert!(!lod_overlaps(leaf, sibling));
        assert!(lod_is_ancestor_of(lod5, sibling));

        // Direct child of parent equals leaf itself
        let parent = leaf.parent();
        assert_eq!(lod_direct_child_containing(parent, leaf), Some(leaf));
    }

    #[test]
    fn stream_reader_concurrent_reads_and_lod_cut_config_filtering() {
        let mut world = VoxelWorld::new();
        // Floor geometry at y = -560..-528, underground rock at y = -700..-640, upper floor at y = -300..-268
        world.fill_box([0, -560, 0], [31, -529, 31], BlockId::GRASS);
        world.fill_box([0, -700, 0], [31, -669, 31], BlockId::STONE);
        world.fill_box([0, -320, 0], [31, -289, 31], BlockId::CASTLE_BRICK);
        world.compact_all();

        let mut stream =
            AethStreamWorld::from_voxel_world(world, MaterialRegistry::new(), "cut_cfg_test");
        let reader = stream.clone_reader();
        assert_eq!(reader.edit_epoch(), 0);

        // Concurrent reader fetch from multiple threads
        std::thread::scope(|s| {
            for _ in 0..4 {
                let r = reader.clone();
                s.spawn(move || {
                    let lc = LodCoord::new(0, BrickCoord::new(0, -18, 0));
                    assert!(r.has_node(lc));
                    assert!(r.get_brick(lc).is_some());
                    let _ = r.get_neighbors(lc);
                });
            }
        });

        let cut = stream.select_visible_lod_cut_with_config(
            DVec3::new(16.0, -500.0, 16.0),
            60.0_f32.to_radians(),
            1080,
            2.0,
            512,
            LodCutConfig {
                frustum_planes: None,
                camera_forward: None,
                active_floor_bounds: Some((-560.0, -360.0)),
            },
        );
        // Upper floor brick (by = -10, world_origin.y = -320 >= -360) must NOT be refined down to LOD0
        assert!(!cut.contains(&LodCoord::new(0, BrickCoord::new(0, -10, 0))));
        // Active floor brick (by = -18, world_origin.y = -576 < -360) IS refined to LOD0
        assert!(cut.contains(&LodCoord::new(0, BrickCoord::new(0, -18, 0))));

        // GI build via StreamReader produces valid 64^3 volume
        let gi = build_coarse_gi_volume_with_reader(&reader, DVec3::new(16.0, -540.0, 16.0), 256.0);
        assert_eq!(gi.radiance_rgba16f.len(), GI_GRID_CELLS);
        assert_eq!(gi.albedo_occ_rgba8.len(), GI_GRID_CELLS);

        // Edit bumps epoch
        stream.set_block(4, -550, 4, BlockId::GOLD_TRIM);
        assert_eq!(reader.edit_epoch(), 1);
    }
}
