//! Hierarchical octree LOD coordinates (`LOD0..LOD5`) and silhouette-preserving
//! 2x2x2 brick downsampling.

use crate::brick::{Brick, BrickStorage};
use aetheris_core::{BRICK_SIZE, BRICK_VOLUME, BlockId, BrickCoord, MaterialRegistry};
use ahash::AHashMap;
use glam::DVec3;

/// Coordinate of a brick at a given LOD level (`0 = full 1m resolution, 5 = 32m/voxel`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct LodCoord {
    pub level: u8,
    pub coord: BrickCoord,
}

impl Ord for LodCoord {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.level, self.coord.0.x, self.coord.0.y, self.coord.0.z).cmp(&(
            other.level,
            other.coord.0.x,
            other.coord.0.y,
            other.coord.0.z,
        ))
    }
}

impl PartialOrd for LodCoord {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl LodCoord {
    #[inline]
    pub const fn new(level: u8, coord: BrickCoord) -> Self {
        Self { level, coord }
    }

    /// World-space side length of one voxel at this LOD level (`2^level` blocks).
    #[inline]
    pub fn voxel_scale(self) -> f32 {
        (1u64 << self.level.min(30)) as f32
    }

    /// World-space side length of the entire `32^3` brick at this LOD level (`32 * 2^level`).
    #[inline]
    pub fn brick_world_size(self) -> f64 {
        32.0 * (1u64 << self.level.min(30)) as f64
    }

    /// Double-precision minimum world corner of this LOD brick.
    #[inline]
    pub fn world_origin(self) -> DVec3 {
        let size = self.brick_world_size();
        DVec3::new(
            self.coord.0.x as f64 * size,
            self.coord.0.y as f64 * size,
            self.coord.0.z as f64 * size,
        )
    }

    /// Parent node at `level + 1` using Euclidean floor division by 2.
    #[inline]
    pub fn parent(self) -> LodCoord {
        LodCoord::new(
            self.level + 1,
            BrickCoord::new(
                self.coord.0.x.div_euclid(2),
                self.coord.0.y.div_euclid(2),
                self.coord.0.z.div_euclid(2),
            ),
        )
    }

    /// The 8 child nodes at `level - 1` ordered by `idx = dx | (dy << 1) | (dz << 2)`.
    #[inline]
    pub fn children(self) -> [LodCoord; 8] {
        let child_level = self.level.saturating_sub(1);
        let bx = self.coord.0.x * 2;
        let by = self.coord.0.y * 2;
        let bz = self.coord.0.z * 2;
        std::array::from_fn(|idx| {
            let dx = (idx & 1) as i32;
            let dy = ((idx >> 1) & 1) as i32;
            let dz = ((idx >> 2) & 1) as i32;
            LodCoord::new(child_level, BrickCoord::new(bx + dx, by + dy, bz + dz))
        })
    }
}

/// Downsample 8 child bricks (`idx = dx | (dy << 1) | (dz << 2)`) into one parent brick.
///
/// Uses exterior exposure weighting and salience thresholding so thin spires,
/// roofs, and emissive beacons survive downsampling while 2-block openings stay open.
/// Returns `None` if the compacted result is uniform air.
pub fn downsample_2x2x2_bricks(
    children: &[Option<&Brick>; 8],
    registry: &MaterialRegistry,
) -> Option<Brick> {
    if children.iter().all(|c| c.is_none()) {
        return None;
    }

    // Fast path: if every present child is uniform with the same block (and missing ones are air).
    if let Some(first_some) = children.iter().flatten().next()
        && let BrickStorage::Uniform(first_id) = first_some.storage
    {
        let all_same_uniform = children.iter().all(|c| match c {
            Some(b) => matches!(b.storage, BrickStorage::Uniform(id) if id == first_id),
            None => first_id.is_air(),
        });
        if all_same_uniform {
            return if first_id.is_air() {
                None
            } else {
                Some(Brick::new_uniform(first_id))
            };
        }
    }

    let mut out = vec![BlockId::AIR; BRICK_VOLUME];
    let mut has_solid = false;

    for (child_idx, child_opt) in children.iter().enumerate() {
        let Some(child) = child_opt else {
            continue;
        };
        let base_ox = (child_idx & 1) * 16;
        let base_oy = ((child_idx >> 1) & 1) * 16;
        let base_oz = ((child_idx >> 2) & 1) * 16;

        match child.storage {
            BrickStorage::Uniform(id) => {
                if id.is_air() {
                    continue;
                }
                has_solid = true;
                for ly in 0..16 {
                    let oy = base_oy + ly;
                    for lz in 0..16 {
                        let oz = base_oz + lz;
                        let row = Brick::index(base_ox, oy, oz);
                        out[row..row + 16].fill(id);
                    }
                }
            }
            BrickStorage::Paletted { .. } => {
                for ly in 0..16 {
                    let oy = base_oy + ly;
                    let cy0 = ly * 2;
                    for lz in 0..16 {
                        let oz = base_oz + lz;
                        let cz0 = lz * 2;
                        for lx in 0..16 {
                            let ox = base_ox + lx;
                            let cx0 = lx * 2;

                            let mut solid_count = 0u8;
                            let mut max_salience = 0.0f32;
                            let mut candidates: [(BlockId, f32); 8] = [(BlockId::AIR, 0.0); 8];
                            let mut n_cand = 0usize;

                            for dy in 0..2 {
                                let vy = cy0 + dy;
                                for dz in 0..2 {
                                    let vz = cz0 + dz;
                                    for dx in 0..2 {
                                        let vx = cx0 + dx;
                                        let bid = child.get(vx, vy, vz);
                                        if bid.is_air() {
                                            continue;
                                        }
                                        solid_count += 1;
                                        let salience = registry.get(bid).salience;
                                        if salience > max_salience {
                                            max_salience = salience;
                                        }

                                        let exposed = count_exposed_faces(child, vx, vy, vz);
                                        let score = salience * (1.0 + 3.0 * exposed as f32);

                                        if let Some(slot) = candidates[..n_cand]
                                            .iter_mut()
                                            .find(|(id, _)| *id == bid)
                                        {
                                            slot.1 += score;
                                        } else {
                                            candidates[n_cand] = (bid, score);
                                            n_cand += 1;
                                        }
                                    }
                                }
                            }

                            if solid_count >= 2 || (solid_count == 1 && max_salience >= 2.5) {
                                let mut best_id = candidates[0].0;
                                let mut best_score = candidates[0].1;
                                for &(id, score) in &candidates[1..n_cand] {
                                    if score > best_score {
                                        best_score = score;
                                        best_id = id;
                                    }
                                }
                                out[Brick::index(ox, oy, oz)] = best_id;
                                has_solid = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if !has_solid {
        return None;
    }
    brick_from_voxels(&out)
}

#[inline]
fn count_exposed_faces(brick: &Brick, vx: usize, vy: usize, vz: usize) -> u32 {
    let mut exposed = 0u32;
    if vx == 0 || brick.get(vx - 1, vy, vz).is_air() {
        exposed += 1;
    }
    if vx == BRICK_SIZE - 1 || brick.get(vx + 1, vy, vz).is_air() {
        exposed += 1;
    }
    if vy == 0 || brick.get(vx, vy - 1, vz).is_air() {
        exposed += 1;
    }
    if vy == BRICK_SIZE - 1 || brick.get(vx, vy + 1, vz).is_air() {
        exposed += 1;
    }
    if vz == 0 || brick.get(vx, vy, vz - 1).is_air() {
        exposed += 1;
    }
    if vz == BRICK_SIZE - 1 || brick.get(vx, vy, vz + 1).is_air() {
        exposed += 1;
    }
    exposed
}

/// Pack a flat `32^3` voxel array (`Brick::index` order) into a compacted `Brick`,
/// returning `None` if all voxels are `BlockId::AIR`.
pub(crate) fn brick_from_voxels(voxels: &[BlockId]) -> Option<Brick> {
    debug_assert_eq!(voxels.len(), BRICK_VOLUME);
    let first = voxels[0];
    if voxels.iter().all(|&b| b == first) {
        return if first.is_air() {
            None
        } else {
            Some(Brick::new_uniform(first))
        };
    }

    let mut palette: Vec<BlockId> = Vec::with_capacity(16);
    let mut pal_map: AHashMap<BlockId, u16> = AHashMap::new();
    let mut indices = vec![0u16; BRICK_VOLUME];

    for (i, &b) in voxels.iter().enumerate() {
        let idx = if palette.len() <= 16 {
            if let Some(pos) = palette.iter().position(|&p| p == b) {
                pos as u16
            } else {
                let pos = palette.len() as u16;
                palette.push(b);
                if palette.len() > 16 {
                    for (pi, &pb) in palette.iter().enumerate() {
                        pal_map.insert(pb, pi as u16);
                    }
                }
                pos
            }
        } else if let Some(&pos) = pal_map.get(&b) {
            pos
        } else {
            let pos = palette.len() as u16;
            palette.push(b);
            pal_map.insert(b, pos);
            pos
        };
        indices[i] = idx;
    }

    let bits_per_block: u8 = if palette.len() <= 2 {
        1
    } else if palette.len() <= 4 {
        2
    } else if palette.len() <= 16 {
        4
    } else if palette.len() <= 256 {
        8
    } else {
        16
    };

    let vals_per_word = 64 / bits_per_block as usize;
    let n_words = BRICK_VOLUME.div_ceil(vals_per_word);
    let mut words = vec![0u64; n_words];
    for (i, &pidx) in indices.iter().enumerate() {
        let word_idx = i / vals_per_word;
        let bit_off = (i % vals_per_word) * bits_per_block as usize;
        words[word_idx] |= (pidx as u64) << bit_off;
    }

    Some(Brick {
        storage: BrickStorage::Paletted {
            palette,
            bits_per_block,
            words,
        },
        revision: 1,
        dirty_mesh: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_coord_hierarchy_roundtrip() {
        let parent = LodCoord::new(3, BrickCoord::new(-2, 1, 0));
        assert_eq!(parent.voxel_scale(), 8.0);
        assert_eq!(parent.brick_world_size(), 256.0);
        assert_eq!(parent.world_origin(), DVec3::new(-512.0, 256.0, 0.0));
        for child in parent.children() {
            assert_eq!(child.level, 2);
            assert_eq!(child.parent(), parent);
        }
    }

    #[test]
    fn thin_spire_survives_and_two_block_arch_remains_open() {
        let registry = MaterialRegistry::new();
        let mut child = Brick::new_uniform(BlockId::AIR);

        // 1. Isolated single high-salience voxel (GOLD_TRIM salience = 3.2 >= 2.5) must survive.
        child.set(4, 4, 4, BlockId::GOLD_TRIM);
        // Isolated single low-salience voxel (STONE salience = 1.0 < 2.5) must be culled.
        child.set(8, 8, 8, BlockId::STONE);

        // 2. Thin 1x1 vertical spire of DARK_SLATE_ROOF (salience = 2.6 >= 2.5)
        for y in 12..24 {
            child.set(14, y, 14, BlockId::DARK_SLATE_ROOF);
        }

        // 3. Stone wall at z = 20..22 with a 2-block-wide, 2-block-tall arch opening at x = 6..8, y = 6..8
        for y in 4..12 {
            for x in 4..12 {
                if !(6..8).contains(&x) || !(6..8).contains(&y) {
                    child.set(x, y, 20, BlockId::STONE);
                    child.set(x, y, 21, BlockId::STONE);
                }
            }
        }

        let children: [Option<&Brick>; 8] =
            [Some(&child), None, None, None, None, None, None, None];
        let parent = downsample_2x2x2_bricks(&children, &registry).expect("non-empty parent");

        // High-salience single block survived
        assert_eq!(parent.get(2, 2, 2), BlockId::GOLD_TRIM);
        // Low-salience single block was culled
        assert_eq!(parent.get(4, 4, 4), BlockId::AIR);
        // Thin spire survived along y = 6..12
        for oy in 6..12 {
            assert_eq!(parent.get(7, oy, 7), BlockId::DARK_SLATE_ROOF);
        }
        // 2-block arch opening at parent voxel (3, 3, 10) stayed open, while surrounding wall is solid
        assert_eq!(parent.get(3, 3, 10), BlockId::AIR);
        assert_eq!(parent.get(2, 3, 10), BlockId::STONE);
        assert_eq!(parent.get(4, 3, 10), BlockId::STONE);
        assert_eq!(parent.get(3, 2, 10), BlockId::STONE);
        assert_eq!(parent.get(3, 4, 10), BlockId::STONE);
    }
}
