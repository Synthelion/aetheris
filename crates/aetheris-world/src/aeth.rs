//! `.aeth` streaming voxel archive builder (`lod_<L>.aethpack` + `lod_<L>.aethidx`,
//! `palette.json`, `manifest.json`) with batched parallel `.mca` conversion and
//! bottom-up `LOD1..LOD5` pyramid construction.

use crate::brick::{Brick, BrickStorage};
use crate::lod::downsample_2x2x2_bricks;
use crate::mc_import::import_mca_region_file;
use aetheris_core::{
    BlockId, BlockShape, BrickCoord, MaterialDef, MaterialRegistry, PaletteManifest, TexturePattern,
};
use ahash::AHashMap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Archive metadata written to `manifest.json` inside an `.aeth` directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AethManifest {
    pub name: String,
    pub bounds_min: [i64; 3],
    pub bounds_max: [i64; 3],
    pub total_blocks: u64,
    pub max_lod: u8,
    pub spawn_pos: [f64; 3],
    pub lod_counts: [usize; 6],
}

/// 24-byte index record in `lod_<L>.aethidx`: `(x, y, z, offset, len)` little-endian.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AethIndexEntry {
    pub coord: BrickCoord,
    pub offset: u64,
    pub len: u32,
}

impl AethIndexEntry {
    pub const BYTE_SIZE: usize = 24;
}

/// Read an `.aethidx` index file into memory.
pub fn read_aeth_index(path: &Path) -> Result<Vec<AethIndexEntry>, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read index {}: {e}", path.display()))?;
    if bytes.len() % AethIndexEntry::BYTE_SIZE != 0 {
        return Err(format!(
            "corrupted index {} (size {} not divisible by 24)",
            path.display(),
            bytes.len()
        ));
    }
    let count = bytes.len() / AethIndexEntry::BYTE_SIZE;
    let mut entries = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<{ AethIndexEntry::BYTE_SIZE }>().0 {
        let x = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let y = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let z = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
        let offset = u64::from_le_bytes(chunk[12..20].try_into().unwrap());
        let len = u32::from_le_bytes(chunk[20..24].try_into().unwrap());
        entries.push(AethIndexEntry {
            coord: BrickCoord::new(x, y, z),
            offset,
            len,
        });
    }
    Ok(entries)
}

/// Write an `.aethidx` index file in little-endian 24-byte records.
pub fn write_aeth_index(path: &Path, entries: &[AethIndexEntry]) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("failed to create index {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for e in entries {
        writer
            .write_all(&e.coord.0.x.to_le_bytes())
            .map_err(|err| err.to_string())?;
        writer
            .write_all(&e.coord.0.y.to_le_bytes())
            .map_err(|err| err.to_string())?;
        writer
            .write_all(&e.coord.0.z.to_le_bytes())
            .map_err(|err| err.to_string())?;
        writer
            .write_all(&e.offset.to_le_bytes())
            .map_err(|err| err.to_string())?;
        writer
            .write_all(&e.len.to_le_bytes())
            .map_err(|err| err.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

/// Thread-safe positional read from a pack file (`pread` on Unix).
#[inline]
pub(crate) fn read_pack_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
            .map_err(|e| format!("read_exact_at({offset}, len={}) failed: {e}", buf.len()))
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut cloned = file
            .try_clone()
            .map_err(|e| format!("file clone failed: {e}"))?;
        cloned
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek({offset}) failed: {e}"))?;
        cloned
            .read_exact(buf)
            .map_err(|e| format!("read_exact({offset}, len={}) failed: {e}", buf.len()))
    }
}

/// Convert a Minecraft save directory (`save_dir/region/*.mca`) into a streaming `.aeth` archive
/// (`lod_0..lod_5`, `palette.json`, `manifest.json`) while keeping peak RAM under 600 MiB.
pub fn convert_mca_dir_to_aeth(save_dir: &Path, out_dir: &Path) -> Result<AethManifest, String> {
    if out_dir
        .try_exists()
        .map_err(|e| format!("check {}: {e}", out_dir.display()))?
    {
        return Err(format!(
            "{} already exists; choose a new output directory",
            out_dir.display()
        ));
    }
    let region_dir = save_dir.join("region");
    let mut mca_files: Vec<PathBuf> = fs::read_dir(&region_dir)
        .map_err(|e| format!("failed to read {}: {e}", region_dir.display()))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("failed scanning {}: {e}", region_dir.display()))?;
    mca_files.retain(|p| p.extension().is_some_and(|e| e == "mca"));

    if mca_files.is_empty() {
        return Err(format!("no .mca files found in {}", region_dir.display()));
    }
    mca_files.sort();

    let parent = out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    let staging = tempfile::Builder::new()
        .prefix(".import-")
        .tempdir_in(parent)
        .map_err(|e| format!("stage import in {}: {e}", parent.display()))?;
    // Keep the manifest below the discovery directory until the archive is complete.
    let archive = staging.path().join("archive");
    fs::create_dir(&archive).map_err(|e| format!("create staging directory: {e}"))?;
    let manifest = build_archive(save_dir, &archive, &mca_files)?;
    crate::AethStreamWorld::open(&archive)?;
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, &archive, CWD, out_dir, RenameFlags::NOREPLACE)
            .map_err(|e| format!("publish {}: {e}", out_dir.display()))?;
    }
    #[cfg(not(target_os = "linux"))]
    fs::rename(&archive, out_dir).map_err(|e| format!("publish {}: {e}", out_dir.display()))?;
    Ok(manifest)
}

fn build_archive(
    save_dir: &Path,
    out_dir: &Path,
    mca_files: &[PathBuf],
) -> Result<AethManifest, String> {
    let summary_path = save_dir.join("world_build_summary.json");
    let has_summary = summary_path.exists();
    let custom_spawn = if has_summary {
        parse_summary_spawn(&summary_path)
    } else {
        None
    };

    let mut registry = MaterialRegistry::new();
    let mut total_blocks: u64 = 0;
    let mut bounds_min = [i64::MAX; 3];
    let mut bounds_max = [i64::MIN; 3];
    let mut any_bricks = false;

    let pack0_path = out_dir.join("lod_0.aethpack");
    let mut pack0_writer = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&pack0_path)
            .map_err(|e| format!("failed to create {}: {e}", pack0_path.display()))?,
    );
    let mut lod0_index: Vec<AethIndexEntry> = Vec::new();
    let mut pack0_offset: u64 = 0;

    type RegionBatchItem = Result<(AHashMap<BrickCoord, Brick>, u64, MaterialRegistry), String>;
    // Process `.mca` files in batches of 2 so peak RAM stays bounded.
    for batch in mca_files.chunks(2) {
        let base_len = registry.len();
        let batch_results: Vec<RegionBatchItem> = batch
            .par_iter()
            .map(|mca_path| {
                let mut local_reg = registry.clone();
                let (bricks, count) = import_mca_region_file(mca_path, &mut local_reg)?;
                Ok((bricks, count, local_reg))
            })
            .collect();

        for res in batch_results {
            let (mut bricks, block_count, local_reg) = res?;
            total_blocks += block_count;

            if local_reg.len() > base_len {
                let mut remap = Vec::with_capacity(local_reg.len());
                for i in 0..base_len {
                    remap.push(BlockId(i as u16));
                }
                let mut needs_remap = false;
                for i in base_len..local_reg.len() {
                    let mc_state = &local_reg.get(BlockId(i as u16)).mc_state;
                    let global_id = registry.register_mc_state(mc_state);
                    if global_id.0 != i as u16 {
                        needs_remap = true;
                    }
                    remap.push(global_id);
                }
                if needs_remap {
                    for brick in bricks.values_mut() {
                        remap_brick_ids(brick, &remap);
                    }
                }
            }

            let mut compressed: Vec<(BrickCoord, Vec<u8>)> = bricks
                .par_iter()
                .map(|(&coord, brick)| (coord, brick.compress_lz4()))
                .collect();
            compressed.sort_unstable_by_key(|(c, _)| (c.0.y, c.0.z, c.0.x));

            for (coord, blob) in compressed {
                let b_orig = coord.block_origin();
                for axis in 0..3 {
                    bounds_min[axis] = bounds_min[axis].min(b_orig[axis]);
                    bounds_max[axis] = bounds_max[axis].max(b_orig[axis] + 31);
                }
                any_bricks = true;

                pack0_writer
                    .write_all(&blob)
                    .map_err(|e| format!("failed writing lod_0.aethpack: {e}"))?;
                let len = blob.len() as u32;
                lod0_index.push(AethIndexEntry {
                    coord,
                    offset: pack0_offset,
                    len,
                });
                pack0_offset += len as u64;
            }
        }
    }

    pack0_writer
        .flush()
        .map_err(|e| format!("failed flushing lod_0.aethpack: {e}"))?;
    drop(pack0_writer);

    lod0_index.sort_unstable_by_key(|e| (e.coord.0.y, e.coord.0.z, e.coord.0.x));
    write_aeth_index(&out_dir.join("lod_0.aethidx"), &lod0_index)?;

    if !any_bricks {
        return Err("no occupied bricks found in Minecraft save".into());
    }

    let mut lod_counts = [0usize; 6];
    lod_counts[0] = lod0_index.len();
    let mut prev_index = lod0_index;

    // Build LOD1..LOD5 bottom-up via parallel child reads + 2x2x2 silhouette-preserving downsampling.
    for level in 1..=5u8 {
        let mut grouped: AHashMap<BrickCoord, [Option<AethIndexEntry>; 8]> = AHashMap::new();
        for entry in prev_index {
            let px = entry.coord.0.x.div_euclid(2);
            let py = entry.coord.0.y.div_euclid(2);
            let pz = entry.coord.0.z.div_euclid(2);
            let parent_coord = BrickCoord::new(px, py, pz);
            let child_idx = (entry.coord.0.x.rem_euclid(2) as usize)
                | ((entry.coord.0.y.rem_euclid(2) as usize) << 1)
                | ((entry.coord.0.z.rem_euclid(2) as usize) << 2);
            grouped.entry(parent_coord).or_insert([None; 8])[child_idx] = Some(entry);
        }

        let mut parent_tasks: Vec<(BrickCoord, [Option<AethIndexEntry>; 8])> =
            grouped.into_iter().collect();
        parent_tasks.sort_unstable_by_key(|(c, _)| (c.0.y, c.0.z, c.0.x));

        let prev_pack = File::open(out_dir.join(format!("lod_{}.aethpack", level - 1)))
            .map_err(|e| format!("failed opening lod_{}.aethpack: {e}", level - 1))?;
        let cur_pack_path = out_dir.join(format!("lod_{level}.aethpack"));
        let mut cur_pack_writer = BufWriter::with_capacity(
            2 * 1024 * 1024,
            File::create(&cur_pack_path)
                .map_err(|e| format!("failed creating {}: {e}", cur_pack_path.display()))?,
        );
        let mut cur_index: Vec<AethIndexEntry> = Vec::with_capacity(parent_tasks.len());
        let mut cur_offset: u64 = 0;

        type CompressedBrick = Option<(BrickCoord, Vec<u8>)>;
        for chunk in parent_tasks.chunks(512) {
            let chunk_blobs: Result<Vec<CompressedBrick>, String> = chunk
                .par_iter()
                .map(|(parent_coord, child_entries)| {
                    let mut decoded: [Option<Brick>; 8] = Default::default();
                    let mut buf = Vec::new();
                    for (slot, entry_opt) in child_entries.iter().enumerate() {
                        if let Some(entry) = entry_opt {
                            buf.resize(entry.len as usize, 0);
                            read_pack_exact_at(&prev_pack, entry.offset, &mut buf)?;
                            decoded[slot] = Some(Brick::decompress_lz4(&buf)?);
                        }
                    }
                    let refs: [Option<&Brick>; 8] = std::array::from_fn(|i| decoded[i].as_ref());
                    Ok(downsample_2x2x2_bricks(&refs, &registry)
                        .map(|b| (*parent_coord, b.compress_lz4())))
                })
                .collect();

            for item in chunk_blobs?.into_iter().flatten() {
                let (coord, blob) = item;
                cur_pack_writer
                    .write_all(&blob)
                    .map_err(|e| format!("failed writing lod_{level}.aethpack: {e}"))?;
                let len = blob.len() as u32;
                cur_index.push(AethIndexEntry {
                    coord,
                    offset: cur_offset,
                    len,
                });
                cur_offset += len as u64;
            }
        }

        cur_pack_writer
            .flush()
            .map_err(|e| format!("failed flushing lod_{level}.aethpack: {e}"))?;
        drop(cur_pack_writer);

        write_aeth_index(&out_dir.join(format!("lod_{level}.aethidx")), &cur_index)?;
        lod_counts[level as usize] = cur_index.len();
        prev_index = cur_index;
    }

    let world_name = save_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("aetheris_world")
        .to_string();

    let spawn_pos = if let Some(sp) = custom_spawn {
        sp
    } else if has_summary {
        [0.0, -559.0, 60.0]
    } else {
        [
            0.5 * (bounds_min[0] + bounds_max[0]) as f64,
            0.5 * (bounds_min[1] + bounds_max[1]) as f64 + 16.0,
            0.5 * (bounds_min[2] + bounds_max[2]) as f64,
        ]
    };

    let manifest = AethManifest {
        name: world_name,
        bounds_min,
        bounds_max,
        total_blocks,
        max_lod: 5,
        spawn_pos,
        lod_counts,
    };

    write_palette_manifest(&out_dir.join("palette.json"), &registry.to_manifest())?;
    write_aeth_manifest(&out_dir.join("manifest.json"), &manifest)?;

    Ok(manifest)
}

fn remap_brick_ids(brick: &mut Brick, remap: &[BlockId]) {
    match &mut brick.storage {
        BrickStorage::Uniform(id) => {
            if let Some(&mapped) = remap.get(id.0 as usize) {
                *id = mapped;
            }
        }
        BrickStorage::Paletted { palette, .. } => {
            for id in palette.iter_mut() {
                if let Some(&mapped) = remap.get(id.0 as usize) {
                    *id = mapped;
                }
            }
        }
    }
}

fn parse_summary_spawn(path: &Path) -> Option<[f64; 3]> {
    let text = fs::read_to_string(path).ok()?;
    let val = json_io::parse_json(&text).ok()?;
    let arr = val.get("spawn_pos")?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
}

pub(crate) fn write_aeth_manifest(path: &Path, manifest: &AethManifest) -> Result<(), String> {
    let json = json_io::format_manifest(manifest);
    fs::write(path, json).map_err(|e| format!("failed writing {}: {e}", path.display()))
}

pub(crate) fn read_aeth_manifest(path: &Path) -> Result<AethManifest, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let val = json_io::parse_json(&text)?;
    json_io::decode_manifest(&val)
}

pub(crate) fn write_palette_manifest(path: &Path, palette: &PaletteManifest) -> Result<(), String> {
    let json = json_io::format_palette(palette);
    fs::write(path, json).map_err(|e| format!("failed writing {}: {e}", path.display()))
}

pub(crate) fn read_palette_manifest(path: &Path) -> Result<PaletteManifest, String> {
    let mut text = String::new();
    File::open(path)
        .and_then(|mut f| f.read_to_string(&mut text))
        .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let val = json_io::parse_json(&text)?;
    json_io::decode_palette(&val)
}

/// Self-contained JSON parser & serializer matching `serde_json` schema for
/// `AethManifest`, `PaletteManifest`, and `world_build_summary.json` without requiring
/// `serde_json` in `crates/aetheris-world/Cargo.toml`.
mod json_io {
    use super::*;
    use std::fmt::Write as FmtWrite;

    #[derive(Clone, Debug)]
    pub(super) enum JsonVal {
        Null,
        Bool(bool),
        Num(f64, Option<i64>),
        Str(String),
        Arr(Vec<JsonVal>),
        Obj(Vec<(String, JsonVal)>),
    }

    impl JsonVal {
        pub fn get(&self, key: &str) -> Option<&JsonVal> {
            match self {
                Self::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match *self {
                Self::Bool(b) => Some(b),
                _ => None,
            }
        }

        pub fn as_i64(&self) -> Option<i64> {
            match *self {
                Self::Num(f, i) => i.or(Some(f as i64)),
                _ => None,
            }
        }

        pub fn as_f64(&self) -> Option<f64> {
            match *self {
                Self::Num(f, _) => Some(f),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[JsonVal]> {
            match self {
                Self::Arr(a) => Some(a.as_slice()),
                _ => None,
            }
        }
    }

    pub(super) fn parse_json(input: &str) -> Result<JsonVal, String> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!("trailing bytes in JSON at {}", parser.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }

        fn expect(&mut self, ch: u8) -> Result<(), String> {
            self.skip_ws();
            if self.bytes.get(self.pos).copied() == Some(ch) {
                self.pos += 1;
                Ok(())
            } else {
                Err(format!("expected '{}' at {}", ch as char, self.pos))
            }
        }

        fn parse_value(&mut self) -> Result<JsonVal, String> {
            match self.peek() {
                Some(b'{') => self.parse_obj(),
                Some(b'[') => self.parse_arr(),
                Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
                Some(b't') => {
                    if self.bytes[self.pos..].starts_with(b"true") {
                        self.pos += 4;
                        Ok(JsonVal::Bool(true))
                    } else {
                        Err("invalid token".into())
                    }
                }
                Some(b'f') => {
                    if self.bytes[self.pos..].starts_with(b"false") {
                        self.pos += 5;
                        Ok(JsonVal::Bool(false))
                    } else {
                        Err("invalid token".into())
                    }
                }
                Some(b'n') => {
                    if self.bytes[self.pos..].starts_with(b"null") {
                        self.pos += 4;
                        Ok(JsonVal::Null)
                    } else {
                        Err("invalid token".into())
                    }
                }
                Some(b'-' | b'0'..=b'9') => self.parse_num(),
                other => Err(format!("unexpected JSON char {:?} at {}", other, self.pos)),
            }
        }

        fn parse_obj(&mut self) -> Result<JsonVal, String> {
            self.pos += 1;
            let mut fields = Vec::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonVal::Obj(fields));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.expect(b':')?;
                let val = self.parse_value()?;
                fields.push((key, val));
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
            Ok(JsonVal::Obj(fields))
        }

        fn parse_arr(&mut self) -> Result<JsonVal, String> {
            self.pos += 1;
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonVal::Arr(items));
            }
            loop {
                let val = self.parse_value()?;
                items.push(val);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
            Ok(JsonVal::Arr(items))
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated JSON escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or("truncated \\u escape")?;
                            self.pos += 4;
                            let code = u32::from_str_radix(
                                std::str::from_utf8(hex).map_err(|_| "bad \\u hex")?,
                                16,
                            )
                            .map_err(|_| "bad \\u hex")?;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("invalid JSON escape \\{}", other as char)),
                    }
                } else if b < 0x80 {
                    out.push(b as char);
                    self.pos += 1;
                } else {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = rest.chars().next().ok_or("EOF in UTF-8")?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            Err("unterminated JSON string".into())
        }

        fn parse_num(&mut self) -> Result<JsonVal, String> {
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let s =
                std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "invalid number")?;
            let int_val = if !s.contains(['.', 'e', 'E']) {
                s.parse::<i64>().ok()
            } else {
                None
            };
            let float_val = s
                .parse::<f64>()
                .map_err(|e| format!("invalid JSON number '{s}': {e}"))?;
            Ok(JsonVal::Num(float_val, int_val))
        }
    }

    fn push_escaped_str(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    #[inline]
    fn push_f64(out: &mut String, v: f64) {
        if v.is_finite() {
            let _ = write!(out, "{v:?}");
        } else {
            out.push_str("0.0");
        }
    }

    #[inline]
    fn push_f32(out: &mut String, v: f32) {
        if v.is_finite() {
            let _ = write!(out, "{v:?}");
        } else {
            out.push_str("0.0");
        }
    }

    pub(super) fn format_manifest(m: &AethManifest) -> String {
        let mut s = String::with_capacity(256);
        s.push_str("{\n  \"name\": ");
        push_escaped_str(&mut s, &m.name);
        let _ = write!(
            s,
            ",\n  \"bounds_min\": [{}, {}, {}],\n  \"bounds_max\": [{}, {}, {}],\n  \"total_blocks\": {},\n  \"max_lod\": {},\n  \"spawn_pos\": [",
            m.bounds_min[0],
            m.bounds_min[1],
            m.bounds_min[2],
            m.bounds_max[0],
            m.bounds_max[1],
            m.bounds_max[2],
            m.total_blocks,
            m.max_lod,
        );
        push_f64(&mut s, m.spawn_pos[0]);
        s.push_str(", ");
        push_f64(&mut s, m.spawn_pos[1]);
        s.push_str(", ");
        push_f64(&mut s, m.spawn_pos[2]);
        let _ = write!(
            s,
            "],\n  \"lod_counts\": [{}, {}, {}, {}, {}, {}]\n}}\n",
            m.lod_counts[0],
            m.lod_counts[1],
            m.lod_counts[2],
            m.lod_counts[3],
            m.lod_counts[4],
            m.lod_counts[5],
        );
        s
    }

    pub(super) fn decode_manifest(v: &JsonVal) -> Result<AethManifest, String> {
        let name = v
            .get("name")
            .and_then(|x| x.as_str())
            .ok_or("manifest missing name")?
            .to_string();
        let bmin = decode_i64_3(v.get("bounds_min").ok_or("manifest missing bounds_min")?)?;
        let bmax = decode_i64_3(v.get("bounds_max").ok_or("manifest missing bounds_max")?)?;
        let total_blocks = v
            .get("total_blocks")
            .and_then(|x| x.as_i64())
            .ok_or("manifest missing total_blocks")? as u64;
        let max_lod = v
            .get("max_lod")
            .and_then(|x| x.as_i64())
            .and_then(|n| u8::try_from(n).ok())
            .filter(|&n| n <= 5)
            .ok_or("invalid or missing max_lod")?;
        let sp_arr = v
            .get("spawn_pos")
            .and_then(|x| x.as_array())
            .ok_or("manifest missing spawn_pos")?;
        if sp_arr.len() < 3 {
            return Err("invalid spawn_pos".into());
        }
        let spawn_pos = [
            sp_arr[0].as_f64().ok_or("bad spawn_pos[0]")?,
            sp_arr[1].as_f64().ok_or("bad spawn_pos[1]")?,
            sp_arr[2].as_f64().ok_or("bad spawn_pos[2]")?,
        ];
        let lc_arr = v
            .get("lod_counts")
            .and_then(|x| x.as_array())
            .ok_or("manifest missing lod_counts")?;
        if lc_arr.len() < 6 {
            return Err("invalid lod_counts".into());
        }
        let lod_counts = [
            lc_arr[0].as_i64().unwrap_or(0) as usize,
            lc_arr[1].as_i64().unwrap_or(0) as usize,
            lc_arr[2].as_i64().unwrap_or(0) as usize,
            lc_arr[3].as_i64().unwrap_or(0) as usize,
            lc_arr[4].as_i64().unwrap_or(0) as usize,
            lc_arr[5].as_i64().unwrap_or(0) as usize,
        ];
        Ok(AethManifest {
            name,
            bounds_min: bmin,
            bounds_max: bmax,
            total_blocks,
            max_lod,
            spawn_pos,
            lod_counts,
        })
    }

    fn decode_i64_3(v: &JsonVal) -> Result<[i64; 3], String> {
        let arr = v.as_array().ok_or("expected [i64; 3]")?;
        if arr.len() < 3 {
            return Err("expected 3 integers".into());
        }
        Ok([
            arr[0].as_i64().ok_or("bad int[0]")?,
            arr[1].as_i64().ok_or("bad int[1]")?,
            arr[2].as_i64().ok_or("bad int[2]")?,
        ])
    }

    fn decode_f32_3(v: &JsonVal) -> Result<[f32; 3], String> {
        let arr = v.as_array().ok_or("expected [f32; 3]")?;
        if arr.len() < 3 {
            return Err("expected 3 floats".into());
        }
        Ok([
            arr[0].as_f64().ok_or("bad f32[0]")? as f32,
            arr[1].as_f64().ok_or("bad f32[1]")? as f32,
            arr[2].as_f64().ok_or("bad f32[2]")? as f32,
        ])
    }

    pub(super) fn format_palette(p: &PaletteManifest) -> String {
        let mut s = String::with_capacity(p.entries.len() * 220 + 32);
        s.push_str("{\n  \"entries\": [\n");
        for (idx, m) in p.entries.iter().enumerate() {
            if idx > 0 {
                s.push_str(",\n");
            }
            s.push_str("    {\"id\": ");
            let _ = write!(s, "{}", m.id.0);
            s.push_str(", \"name\": ");
            push_escaped_str(&mut s, &m.name);
            s.push_str(", \"mc_state\": ");
            push_escaped_str(&mut s, &m.mc_state);
            s.push_str(", \"base_color\": [");
            push_f32(&mut s, m.base_color[0]);
            s.push(',');
            push_f32(&mut s, m.base_color[1]);
            s.push(',');
            push_f32(&mut s, m.base_color[2]);
            s.push_str("], \"roughness\": ");
            push_f32(&mut s, m.roughness);
            s.push_str(", \"metallic\": ");
            push_f32(&mut s, m.metallic);
            s.push_str(", \"emissive\": [");
            push_f32(&mut s, m.emissive[0]);
            s.push(',');
            push_f32(&mut s, m.emissive[1]);
            s.push(',');
            push_f32(&mut s, m.emissive[2]);
            let _ = write!(
                s,
                "], \"tex_top\": {}, \"tex_side\": {}, \"tex_bottom\": {}, \"is_opaque\": {}, \"is_water\": {}, \"shape\": ",
                m.tex_top, m.tex_side, m.tex_bottom, m.is_opaque, m.is_water
            );
            match m.shape {
                BlockShape::FullCube => s.push_str("\"FullCube\""),
                BlockShape::Slab { top } => {
                    let _ = write!(s, "{{\"Slab\":{{\"top\":{top}}}}}");
                }
                BlockShape::Stair { facing, top } => {
                    let _ = write!(s, "{{\"Stair\":{{\"facing\":{facing},\"top\":{top}}}}}");
                }
                BlockShape::WallOrFence { mask } => {
                    let _ = write!(s, "{{\"WallOrFence\":{{\"mask\":{mask}}}}}");
                }
                BlockShape::PaneOrBar { mask } => {
                    let _ = write!(s, "{{\"PaneOrBar\":{{\"mask\":{mask}}}}}");
                }
                BlockShape::SmallDeco => s.push_str("\"SmallDeco\""),
                BlockShape::Cross => s.push_str("\"Cross\""),
            }
            s.push_str(", \"salience\": ");
            push_f32(&mut s, m.salience);
            s.push_str(", \"pattern_kind\": \"");
            s.push_str(pattern_to_str(m.pattern_kind));
            s.push_str("\"}");
        }
        s.push_str("\n  ]\n}\n");
        s
    }

    pub(super) fn decode_palette(v: &JsonVal) -> Result<PaletteManifest, String> {
        let arr = v
            .get("entries")
            .and_then(|x| x.as_array())
            .ok_or("palette.json missing entries")?;
        let mut entries = Vec::with_capacity(arr.len());
        for item in arr {
            let id = BlockId(
                item.get("id")
                    .and_then(|x| x.as_i64())
                    .ok_or("material missing id")? as u16,
            );
            let name = item
                .get("name")
                .and_then(|x| x.as_str())
                .ok_or("material missing name")?
                .to_string();
            let mc_state = item
                .get("mc_state")
                .and_then(|x| x.as_str())
                .ok_or("material missing mc_state")?
                .to_string();
            let base_color = decode_f32_3(item.get("base_color").ok_or("missing base_color")?)?;
            let roughness = item
                .get("roughness")
                .and_then(|x| x.as_f64())
                .ok_or("missing roughness")? as f32;
            let metallic = item
                .get("metallic")
                .and_then(|x| x.as_f64())
                .ok_or("missing metallic")? as f32;
            let emissive = decode_f32_3(item.get("emissive").ok_or("missing emissive")?)?;
            let tex_top = item
                .get("tex_top")
                .and_then(|x| x.as_i64())
                .ok_or("missing tex_top")? as u16;
            let tex_side = item
                .get("tex_side")
                .and_then(|x| x.as_i64())
                .ok_or("missing tex_side")? as u16;
            let tex_bottom = item
                .get("tex_bottom")
                .and_then(|x| x.as_i64())
                .ok_or("missing tex_bottom")? as u16;
            let is_opaque = item
                .get("is_opaque")
                .and_then(|x| x.as_bool())
                .ok_or("missing is_opaque")?;
            let is_water = item
                .get("is_water")
                .and_then(|x| x.as_bool())
                .ok_or("missing is_water")?;
            let shape = decode_shape(item.get("shape").ok_or("missing shape")?)?;
            let salience = item
                .get("salience")
                .and_then(|x| x.as_f64())
                .ok_or("missing salience")? as f32;
            let pattern_kind = str_to_pattern(
                item.get("pattern_kind")
                    .and_then(|x| x.as_str())
                    .ok_or("missing pattern_kind")?,
            )?;
            entries.push(MaterialDef {
                id,
                name,
                mc_state,
                base_color,
                roughness,
                metallic,
                emissive,
                tex_top,
                tex_side,
                tex_bottom,
                is_opaque,
                is_water,
                shape,
                salience,
                pattern_kind,
            });
        }
        Ok(PaletteManifest { entries })
    }

    fn decode_shape(v: &JsonVal) -> Result<BlockShape, String> {
        if let Some(s) = v.as_str() {
            return match s {
                "FullCube" => Ok(BlockShape::FullCube),
                "SmallDeco" => Ok(BlockShape::SmallDeco),
                "Cross" => Ok(BlockShape::Cross),
                other => Err(format!("unknown BlockShape '{other}'")),
            };
        }
        if let Some(s) = v.get("Slab") {
            let top = s.get("top").and_then(|x| x.as_bool()).unwrap_or(false);
            return Ok(BlockShape::Slab { top });
        }
        if let Some(s) = v.get("Stair") {
            let facing = s.get("facing").and_then(|x| x.as_i64()).unwrap_or(0) as u8;
            let top = s.get("top").and_then(|x| x.as_bool()).unwrap_or(false);
            return Ok(BlockShape::Stair { facing, top });
        }
        if let Some(s) = v.get("WallOrFence") {
            let mask = s.get("mask").and_then(|x| x.as_i64()).unwrap_or(0) as u8;
            return Ok(BlockShape::WallOrFence { mask });
        }
        if let Some(s) = v.get("PaneOrBar") {
            let mask = s.get("mask").and_then(|x| x.as_i64()).unwrap_or(0) as u8;
            return Ok(BlockShape::PaneOrBar { mask });
        }
        Err("invalid BlockShape JSON".into())
    }

    fn pattern_to_str(p: TexturePattern) -> &'static str {
        match p {
            TexturePattern::Empty => "Empty",
            TexturePattern::StoneNoise => "StoneNoise",
            TexturePattern::BrickMortar => "BrickMortar",
            TexturePattern::MarbleVeins => "MarbleVeins",
            TexturePattern::SlateShingles => "SlateShingles",
            TexturePattern::GrassTop => "GrassTop",
            TexturePattern::DirtSpeckle => "DirtSpeckle",
            TexturePattern::WoodPlanks => "WoodPlanks",
            TexturePattern::GoldFiligree => "GoldFiligree",
            TexturePattern::ObsidianGlass => "ObsidianGlass",
            TexturePattern::MossyStone => "MossyStone",
            TexturePattern::FrostedGlass => "FrostedGlass",
            TexturePattern::WaterRipples => "WaterRipples",
            TexturePattern::CrystalFacets => "CrystalFacets",
            TexturePattern::LanternLattice => "LanternLattice",
            TexturePattern::FoliageLeaf => "FoliageLeaf",
        }
    }

    fn str_to_pattern(s: &str) -> Result<TexturePattern, String> {
        match s {
            "Empty" => Ok(TexturePattern::Empty),
            "StoneNoise" => Ok(TexturePattern::StoneNoise),
            "BrickMortar" => Ok(TexturePattern::BrickMortar),
            "MarbleVeins" => Ok(TexturePattern::MarbleVeins),
            "SlateShingles" => Ok(TexturePattern::SlateShingles),
            "GrassTop" => Ok(TexturePattern::GrassTop),
            "DirtSpeckle" => Ok(TexturePattern::DirtSpeckle),
            "WoodPlanks" => Ok(TexturePattern::WoodPlanks),
            "GoldFiligree" => Ok(TexturePattern::GoldFiligree),
            "ObsidianGlass" => Ok(TexturePattern::ObsidianGlass),
            "MossyStone" => Ok(TexturePattern::MossyStone),
            "FrostedGlass" => Ok(TexturePattern::FrostedGlass),
            "WaterRipples" => Ok(TexturePattern::WaterRipples),
            "CrystalFacets" => Ok(TexturePattern::CrystalFacets),
            "LanternLattice" => Ok(TexturePattern::LanternLattice),
            "FoliageLeaf" => Ok(TexturePattern::FoliageLeaf),
            other => Err(format!("unknown TexturePattern '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_palette_recovers_plant_and_log_surfaces() {
        let mut reg = MaterialRegistry::new();
        let flower = reg.register_mc_state("minecraft:blue_orchid");
        let log = reg.register_mc_state("minecraft:oak_log[axis=x]");
        let mut pal = reg.to_manifest();
        pal.entries[flower.0 as usize].shape = aetheris_core::BlockShape::FullCube;
        pal.entries[log.0 as usize].tex_side = 7;
        let reg = MaterialRegistry::from_manifest(pal);
        assert_eq!(reg.get(flower).shape, aetheris_core::BlockShape::Cross);
        assert!(!reg.get(flower).is_opaque);
        assert_ne!(reg.get(log).tex_side, 7);
        assert_ne!(reg.get(log).tex_side, reg.get(log).tex_top);
        assert_eq!(reg.to_gpu_table()[log.0 as usize].tex_and_flags[3] & 48, 16);
    }

    #[test]
    fn json_manifest_and_palette_roundtrip() {
        let manifest = AethManifest {
            name: "Citadel\"Test".into(),
            bounds_min: [-512, -592, -512],
            bounds_max: [511, 1280, 511],
            total_blocks: 946_254_877,
            max_lod: 5,
            spawn_pos: [0.0, -559.0, 60.0],
            lod_counts: [1000, 200, 50, 12, 4, 1],
        };
        let encoded = json_io::format_manifest(&manifest);
        let parsed = json_io::decode_manifest(&json_io::parse_json(&encoded).unwrap()).unwrap();
        assert_eq!(parsed, manifest);

        let mut reg = MaterialRegistry::new();
        reg.register_mc_state("minecraft:oak_stairs[facing=east,half=top]");
        reg.register_mc_state("minecraft:stone_brick_slab[type=bottom]");
        reg.register_mc_state("minecraft:cobblestone_wall[east=tall,north=none,up=true]");
        reg.register_mc_state("minecraft:iron_bars[north=true,south=true]");
        reg.register_mc_state("minecraft:lantern[hanging=true]");
        reg.register_mc_state("minecraft:poppy");
        reg.register_mc_state("minecraft:birch_log[axis=z]");

        let pal = reg.to_manifest();
        let pal_json = json_io::format_palette(&pal);
        let pal_decoded =
            json_io::decode_palette(&json_io::parse_json(&pal_json).unwrap()).unwrap();
        assert_eq!(pal_decoded.entries.len(), pal.entries.len());
        for (a, b) in pal.entries.iter().zip(pal_decoded.entries.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.mc_state, b.mc_state);
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.pattern_kind, b.pattern_kind);
        }
    }
}
