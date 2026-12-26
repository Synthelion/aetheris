//! Minecraft world & schematic importers (`.mca` Anvil regions, Sponge `.schem` v2/v3,
//! and Litematica `.litematic` with spanning bit-packing).

use crate::brick::Brick;
use crate::lod::brick_from_voxels;
use crate::nbt::{NbtValue, parse_gzip_nbt, parse_nbt, parse_zlib_nbt};
use crate::world::VoxelWorld;
use aetheris_core::{BRICK_VOLUME, BlockId, BrickCoord, MaterialRegistry};
use ahash::AHashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

const MAX_SCHEMATIC_VOXELS: u64 = 128 * 1024 * 1024;

fn read_import_file(path: &Path) -> Result<Vec<u8>, String> {
    const LIMIT: u64 = 256 * 1024 * 1024;
    let mut data = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(LIMIT + 1).read_to_end(&mut data))
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if data.len() as u64 > LIMIT {
        return Err(format!("{} exceeds 256 MiB", path.display()));
    }
    Ok(data)
}

fn schematic_volume(origin: [i64; 3], size: [i64; 3]) -> Result<u64, String> {
    let mut volume = 1u64;
    for (start, delta) in origin.into_iter().zip(size) {
        volume = volume
            .checked_mul(delta.unsigned_abs())
            .filter(|&n| n <= MAX_SCHEMATIC_VOXELS)
            .ok_or("schematic volume exceeds limit")?;
        let end = start
            .checked_add(delta - delta.signum())
            .ok_or("schematic coordinate overflow")?;
        if [start, end]
            .iter()
            .any(|&v| aetheris_core::split_block_coord(v, 0, 0).is_none())
        {
            return Err("schematic outside brick grid".into());
        }
    }
    Ok(volume)
}

/// Format a Minecraft blockstate NBT compound (`Name` + optional `Properties`) into canonical
/// sorted `Name[k1=v1,k2=v2,...]` form.
pub fn format_block_state_nbt(comp: &NbtValue) -> String {
    let name = comp
        .get("Name")
        .and_then(|v| v.as_str())
        .unwrap_or("minecraft:air");

    let Some(props) = comp.get("Properties").and_then(|v| v.as_compound()) else {
        return name.to_owned();
    };
    if props.is_empty() {
        return name.to_owned();
    }

    let mut pairs: Vec<(&str, String)> = props
        .iter()
        .filter_map(|(k, v)| {
            let val_str = match v {
                NbtValue::String(s) => s.clone(),
                NbtValue::Byte(b) => b.to_string(),
                NbtValue::Short(s) => s.to_string(),
                NbtValue::Int(i) => i.to_string(),
                NbtValue::Long(l) => l.to_string(),
                _ => return None,
            };
            Some((k.as_str(), val_str))
        })
        .collect();

    if pairs.is_empty() {
        return name.to_owned();
    }
    pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let mut out = String::with_capacity(name.len() + pairs.len() * 16);
    out.push_str(name);
    out.push('[');
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out.push(']');
    out
}

/// Import a single `.mca` Anvil region file (MC 1.16..1.21.4, including extended Y `-2032..+2031`)
/// into sparse `32^3` bricks. Returns `(bricks_map, non_air_block_count)`.
pub fn import_mca_region_file(
    path: &Path,
    registry: &mut MaterialRegistry,
) -> Result<(AHashMap<BrickCoord, Brick>, u64), String> {
    let data = read_import_file(path)?;
    if data.len() < 8192 {
        return Err(format!(
            "truncated .mca header in {} ({} bytes)",
            path.display(),
            data.len()
        ));
    }

    let mut bricks: AHashMap<BrickCoord, Brick> = AHashMap::new();
    let mut non_air_blocks: u64 = 0;

    // Process chunks in 2x2 brick-column quads so each BrickCoord's 32^3 voxel buffer
    // can be filled directly without per-voxel bit-packing and packed in one pass.
    for qz in 0..16usize {
        for qx in 0..16usize {
            let mut quad_voxels: AHashMap<BrickCoord, Vec<BlockId>> = AHashMap::new();
            let mut expected_bx: Option<i32> = None;
            let mut expected_bz: Option<i32> = None;

            for dz in 0..2usize {
                for dx in 0..2usize {
                    let slot = (qz * 2 + dz) * 32 + (qx * 2 + dx);
                    let entry = u32::from_be_bytes([
                        data[slot * 4],
                        data[slot * 4 + 1],
                        data[slot * 4 + 2],
                        data[slot * 4 + 3],
                    ]);
                    let off_sectors = (entry >> 8) as usize;
                    let sector_count = (entry & 0xFF) as usize;
                    if entry == 0 {
                        continue;
                    }

                    let byte_off = off_sectors * 4096;
                    if off_sectors < 2 || sector_count == 0 || byte_off + 5 > data.len() {
                        return Err(format!(
                            "invalid chunk location {slot} in {}",
                            path.display()
                        ));
                    }
                    let length = u32::from_be_bytes([
                        data[byte_off],
                        data[byte_off + 1],
                        data[byte_off + 2],
                        data[byte_off + 3],
                    ]) as usize;
                    let payload_end = byte_off + 4 + length;
                    if length <= 1 || length + 4 > sector_count * 4096 || payload_end > data.len() {
                        return Err(format!("invalid chunk length {slot} in {}", path.display()));
                    }
                    let comp_type = data[byte_off + 4];
                    let payload = &data[byte_off + 5..payload_end];

                    let (_, root) = match comp_type {
                        1 => parse_gzip_nbt(payload)?,
                        2 => parse_zlib_nbt(payload)?,
                        3 => parse_nbt(payload)?,
                        other => {
                            return Err(format!(
                                "unsupported compression type {other} in {}",
                                path.display()
                            ));
                        }
                    };

                    let chunk = root.get("Level").unwrap_or(&root);
                    let Some(chunk_x) =
                        chunk.get("xPos").and_then(|v| v.as_i32()).map(|v| v as i64)
                    else {
                        continue;
                    };
                    let Some(chunk_z) =
                        chunk.get("zPos").and_then(|v| v.as_i32()).map(|v| v as i64)
                    else {
                        continue;
                    };
                    let Some(sections) = chunk
                        .get("sections")
                        .or_else(|| chunk.get("Sections"))
                        .and_then(|v| v.as_list())
                    else {
                        continue;
                    };

                    let bx = chunk_x.div_euclid(2) as i32;
                    let bz = chunk_z.div_euclid(2) as i32;
                    let ox = (chunk_x.rem_euclid(2) as usize) * 16;
                    let oz = (chunk_z.rem_euclid(2) as usize) * 16;

                    let aligned = match (expected_bx, expected_bz) {
                        (None, None) => {
                            expected_bx = Some(bx);
                            expected_bz = Some(bz);
                            true
                        }
                        (Some(ebx), Some(ebz)) => ebx == bx && ebz == bz,
                        _ => false,
                    };

                    for sec in sections {
                        let Some(sec_y) = sec.get("Y").and_then(|v| {
                            v.as_i8()
                                .map(|x| x as i64)
                                .or_else(|| v.as_i32().map(|x| x as i8 as i64))
                        }) else {
                            continue;
                        };

                        let (palette_val, data_val) = if let Some(bs) = sec.get("block_states") {
                            (bs.get("palette"), bs.get("data"))
                        } else {
                            (sec.get("Palette"), sec.get("BlockStates"))
                        };

                        let Some(palette_list) = palette_val.and_then(|v| v.as_list()) else {
                            continue;
                        };
                        if palette_list.is_empty() {
                            continue;
                        }

                        let mut pal_ids = Vec::with_capacity(palette_list.len());
                        for entry in palette_list {
                            let state_str = format_block_state_nbt(entry);
                            pal_ids.push(registry.register_mc_state(&state_str));
                        }

                        let by = sec_y.div_euclid(2) as i32;
                        let oy = (sec_y.rem_euclid(2) as usize) * 16;
                        let coord = BrickCoord::new(bx, by, bz);

                        if pal_ids.len() == 1 {
                            let bid = pal_ids[0];
                            if bid.is_air() {
                                continue;
                            }
                            non_air_blocks += 4096;
                            if aligned {
                                let vox = quad_voxels
                                    .entry(coord)
                                    .or_insert_with(|| vec![BlockId::AIR; BRICK_VOLUME]);
                                for y in 0..16 {
                                    for z in 0..16 {
                                        let row = Brick::index(ox, oy + y, oz + z);
                                        vox[row..row + 16].fill(bid);
                                    }
                                }
                            } else {
                                let brick = bricks
                                    .entry(coord)
                                    .or_insert_with(|| Brick::new_uniform(BlockId::AIR));
                                for y in 0..16 {
                                    for z in 0..16 {
                                        for x in 0..16 {
                                            brick.set(ox + x, oy + y, oz + z, bid);
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        if pal_ids.iter().all(|b| b.is_air()) {
                            continue;
                        }

                        let Some(data_longs) = data_val.and_then(|v| v.as_long_array()) else {
                            continue;
                        };
                        let bits = 4usize.max(((pal_ids.len() - 1).ilog2() + 1) as usize);
                        let vals_per_long = 64 / bits;
                        let mask = (1u64 << bits) - 1;

                        if aligned {
                            let vox = quad_voxels
                                .entry(coord)
                                .or_insert_with(|| vec![BlockId::AIR; BRICK_VOLUME]);
                            for y in 0..16usize {
                                for z in 0..16usize {
                                    let row_base = Brick::index(ox, oy + y, oz + z);
                                    let idx_base = (y << 8) | (z << 4);
                                    for x in 0..16usize {
                                        let idx = idx_base | x;
                                        let long_idx = idx / vals_per_long;
                                        if long_idx >= data_longs.len() {
                                            break;
                                        }
                                        let bit_off = (idx % vals_per_long) * bits;
                                        let pal_idx = ((data_longs[long_idx] as u64 >> bit_off)
                                            & mask)
                                            as usize;
                                        let bid =
                                            pal_ids.get(pal_idx).copied().unwrap_or(BlockId::AIR);
                                        if !bid.is_air() {
                                            non_air_blocks += 1;
                                            vox[row_base + x] = bid;
                                        }
                                    }
                                }
                            }
                        } else {
                            for y in 0..16usize {
                                for z in 0..16usize {
                                    let idx_base = (y << 8) | (z << 4);
                                    for x in 0..16usize {
                                        let idx = idx_base | x;
                                        let long_idx = idx / vals_per_long;
                                        if long_idx >= data_longs.len() {
                                            break;
                                        }
                                        let bit_off = (idx % vals_per_long) * bits;
                                        let pal_idx = ((data_longs[long_idx] as u64 >> bit_off)
                                            & mask)
                                            as usize;
                                        let bid =
                                            pal_ids.get(pal_idx).copied().unwrap_or(BlockId::AIR);
                                        if !bid.is_air() {
                                            non_air_blocks += 1;
                                            let brick = bricks.entry(coord).or_insert_with(|| {
                                                Brick::new_uniform(BlockId::AIR)
                                            });
                                            brick.set(ox + x, oy + y, oz + z, bid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (coord, vox) in quad_voxels {
                if let Some(brick) = brick_from_voxels(&vox) {
                    bricks.insert(coord, brick);
                }
            }
        }
    }

    bricks.retain(|_, brick| {
        brick.compact();
        !brick.is_uniform_air()
    });

    Ok((bricks, non_air_blocks))
}

/// Load a Sponge `.schem` file (v2 or v3) into a `VoxelWorld`, returning `(world, bounds_min, bounds_max)`.
pub fn load_schem_file(
    path: &Path,
    registry: &mut MaterialRegistry,
) -> Result<(VoxelWorld, [i64; 3], [i64; 3]), String> {
    let raw = read_import_file(path)?;
    let (_, root) = parse_auto_nbt(&raw)?;

    // Sponge v3 wraps schematic fields inside `"Schematic"`, whereas v2 puts them at root.
    let schem = root.get("Schematic").unwrap_or(&root);

    let width = schem
        .get("Width")
        .and_then(|v| v.as_i64())
        .ok_or("missing Width in .schem")?;
    let height = schem
        .get("Height")
        .and_then(|v| v.as_i64())
        .ok_or("missing Height in .schem")?;
    let length = schem
        .get("Length")
        .and_then(|v| v.as_i64())
        .ok_or("missing Length in .schem")?;

    if width <= 0 || height <= 0 || length <= 0 {
        return Err(format!(
            "invalid .schem dimensions: {width}x{height}x{length}"
        ));
    }

    let offset = extract_schem_offset(schem);
    let volume = schematic_volume(offset, [width, height, length])?;

    // v3 uses `Blocks.Palette` + `Blocks.Data`; v2 uses `Palette` + `BlockData`.
    let (palette_nbt, data_bytes) = if let Some(blocks) = schem.get("Blocks") {
        let pal = blocks
            .get("Palette")
            .and_then(|v| v.as_compound())
            .ok_or("missing Blocks.Palette in v3 .schem")?;
        let data = blocks
            .get("Data")
            .and_then(|v| v.as_byte_array())
            .ok_or("missing Blocks.Data in v3 .schem")?;
        (pal, data)
    } else {
        let pal = schem
            .get("Palette")
            .and_then(|v| v.as_compound())
            .ok_or("missing Palette in .schem")?;
        let data = schem
            .get("BlockData")
            .and_then(|v| v.as_byte_array())
            .ok_or("missing BlockData in .schem")?;
        (pal, data)
    };

    if volume > data_bytes.len() as u64 {
        return Err("truncated schematic block data".into());
    }
    let mut pal_lookup = AHashMap::with_capacity(palette_nbt.len());
    for (state_str, val) in palette_nbt {
        let id = val
            .as_i32()
            .filter(|&n| n >= 0)
            .ok_or("invalid schematic palette ID")?;
        pal_lookup.insert(id as u32, registry.register_mc_state(state_str));
    }

    let mut world = VoxelWorld::new();
    let mut bounds_min = [i64::MAX; 3];
    let mut bounds_max = [i64::MIN; 3];
    let mut any_solid = false;

    let mut byte_pos = 0usize;
    for y in 0..height {
        for z in 0..length {
            for x in 0..width {
                let pal_idx = read_varint(data_bytes, &mut byte_pos)?;
                let bid = *pal_lookup
                    .get(&pal_idx)
                    .ok_or("unknown schematic palette ID")?;
                if !bid.is_air() {
                    let wx = offset[0] + x;
                    let wy = offset[1] + y;
                    let wz = offset[2] + z;
                    world.set_block(wx, wy, wz, bid);
                    update_bounds(&mut bounds_min, &mut bounds_max, wx, wy, wz);
                    any_solid = true;
                }
            }
        }
    }

    world.compact_all();
    if !any_solid {
        bounds_min = offset;
        bounds_max = [
            offset[0] + width - 1,
            offset[1] + height - 1,
            offset[2] + length - 1,
        ];
    }

    Ok((world, bounds_min, bounds_max))
}

/// Load a Litematica `.litematic` file into a `VoxelWorld`, handling spanning bit-packing and
/// negative region sizes. Returns `(world, bounds_min, bounds_max)`.
pub fn load_litematic_file(
    path: &Path,
    registry: &mut MaterialRegistry,
) -> Result<(VoxelWorld, [i64; 3], [i64; 3]), String> {
    let raw = read_import_file(path)?;
    let (_, root) = parse_auto_nbt(&raw)?;

    let regions = root
        .get("Regions")
        .and_then(|v| v.as_compound())
        .ok_or("missing Regions compound in .litematic")?;

    let mut world = VoxelWorld::new();
    let mut bounds_min = [i64::MAX; 3];
    let mut bounds_max = [i64::MIN; 3];
    let mut any_solid = false;

    let mut remaining = MAX_SCHEMATIC_VOXELS;
    for region in regions.values() {
        let Some(pos) = region.get("Position") else {
            continue;
        };
        let Some(size) = region.get("Size") else {
            continue;
        };
        let px = pos.get("x").and_then(|v| v.as_i64()).unwrap_or(0);
        let py = pos.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
        let pz = pos.get("z").and_then(|v| v.as_i64()).unwrap_or(0);

        let raw_sx = size.get("x").and_then(|v| v.as_i64()).unwrap_or(0);
        let raw_sy = size.get("y").and_then(|v| v.as_i64()).unwrap_or(0);
        let raw_sz = size.get("z").and_then(|v| v.as_i64()).unwrap_or(0);

        if raw_sx == 0 || raw_sy == 0 || raw_sz == 0 {
            continue;
        }
        let volume = schematic_volume([px, py, pz], [raw_sx, raw_sy, raw_sz])?;
        remaining = remaining
            .checked_sub(volume)
            .ok_or("combined region volume exceeds limit")?;
        let [sx, sy, sz] = [raw_sx, raw_sy, raw_sz].map(i64::abs);

        let min_x = if raw_sx < 0 { px + raw_sx + 1 } else { px };
        let min_y = if raw_sy < 0 { py + raw_sy + 1 } else { py };
        let min_z = if raw_sz < 0 { pz + raw_sz + 1 } else { pz };

        let Some(palette_list) = region.get("BlockStatePalette").and_then(|v| v.as_list()) else {
            continue;
        };
        if palette_list.is_empty() {
            continue;
        }

        let mut pal_ids = Vec::with_capacity(palette_list.len());
        for entry in palette_list {
            let state_str = format_block_state_nbt(entry);
            pal_ids.push(registry.register_mc_state(&state_str));
        }

        if pal_ids.len() == 1 {
            let bid = pal_ids[0];
            if !bid.is_air() {
                let max_x = min_x + sx - 1;
                let max_y = min_y + sy - 1;
                let max_z = min_z + sz - 1;
                world.fill_box([min_x, min_y, min_z], [max_x, max_y, max_z], bid);
                update_bounds(&mut bounds_min, &mut bounds_max, min_x, min_y, min_z);
                update_bounds(&mut bounds_min, &mut bounds_max, max_x, max_y, max_z);
                any_solid = true;
            }
            continue;
        }

        let words = region
            .get("BlockStates")
            .and_then(|v| v.as_long_array())
            .ok_or("missing BlockStates")?;
        let bits = 2usize.max(((pal_ids.len() - 1).ilog2() + 1) as usize);
        if (volume * bits as u64).div_ceil(64) > words.len() as u64 {
            return Err("truncated BlockStates".into());
        }
        let mask = (1u64 << bits) - 1;

        for y in 0..sy {
            let wy = min_y + y;
            let y_off = y * sx * sz;
            for z in 0..sz {
                let wz = min_z + z;
                let yz_off = y_off + z * sx;
                for x in 0..sx {
                    let idx = (yz_off + x) as usize;
                    let bit_pos = idx * bits;
                    let word_idx = bit_pos / 64;
                    let bit_in_word = bit_pos % 64;
                    let mut raw_val = (words[word_idx] as u64) >> bit_in_word;
                    if bit_in_word + bits > 64 && word_idx + 1 < words.len() {
                        raw_val |= (words[word_idx + 1] as u64) << (64 - bit_in_word);
                    }
                    let pal_idx = (raw_val & mask) as usize;
                    let bid = *pal_ids
                        .get(pal_idx)
                        .ok_or("unknown Litematica palette ID")?;
                    if !bid.is_air() {
                        let wx = min_x + x;
                        world.set_block(wx, wy, wz, bid);
                        update_bounds(&mut bounds_min, &mut bounds_max, wx, wy, wz);
                        any_solid = true;
                    }
                }
            }
        }
    }

    world.compact_all();
    if !any_solid {
        bounds_min = [0, 0, 0];
        bounds_max = [0, 0, 0];
    }

    Ok((world, bounds_min, bounds_max))
}

fn parse_auto_nbt(bytes: &[u8]) -> Result<(String, NbtValue), String> {
    if bytes.starts_with(&[0x1F, 0x8B]) {
        parse_gzip_nbt(bytes)
    } else if bytes.starts_with(&[0x78]) {
        parse_zlib_nbt(bytes).or_else(|_| parse_nbt(bytes))
    } else {
        parse_nbt(bytes)
    }
}

fn extract_schem_offset(schem: &NbtValue) -> [i64; 3] {
    if let Some(arr) = schem.get("Offset").and_then(|v| v.as_int_array())
        && arr.len() >= 3
    {
        return [arr[0] as i64, arr[1] as i64, arr[2] as i64];
    }
    if let Some(meta) = schem.get("Metadata") {
        let ox = meta.get("WEOffsetX").and_then(|v| v.as_i64()).unwrap_or(0);
        let oy = meta.get("WEOffsetY").and_then(|v| v.as_i64()).unwrap_or(0);
        let oz = meta.get("WEOffsetZ").and_then(|v| v.as_i64()).unwrap_or(0);
        return [ox, oy, oz];
    }
    [0, 0, 0]
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let &b = data
            .get(*pos)
            .ok_or_else(|| format!("truncated VarInt at byte offset {}", *pos))?;
        *pos += 1;
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 35 {
            return Err("VarInt too wide".into());
        }
    }
}

#[inline]
fn update_bounds(min: &mut [i64; 3], max: &mut [i64; 3], x: i64, y: i64, z: i64) {
    min[0] = min[0].min(x);
    min[1] = min[1].min(y);
    min[2] = min[2].min(z);
    max[0] = max[0].max(x);
    max[1] = max[1].max(y);
    max[2] = max[2].max(z);
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::{GzEncoder, ZlibEncoder};
    use std::io::Write;
    use std::path::PathBuf;

    fn nbt_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn nbt_tag_header(buf: &mut Vec<u8>, tag_id: u8, name: &str) {
        buf.push(tag_id);
        nbt_str(buf, name);
    }

    fn nbt_byte(buf: &mut Vec<u8>, name: &str, v: i8) {
        nbt_tag_header(buf, 1, name);
        buf.push(v as u8);
    }

    fn nbt_short(buf: &mut Vec<u8>, name: &str, v: i16) {
        nbt_tag_header(buf, 2, name);
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn nbt_int(buf: &mut Vec<u8>, name: &str, v: i32) {
        nbt_tag_header(buf, 3, name);
        buf.extend_from_slice(&v.to_be_bytes());
    }

    fn nbt_string(buf: &mut Vec<u8>, name: &str, v: &str) {
        nbt_tag_header(buf, 8, name);
        nbt_str(buf, v);
    }

    fn nbt_byte_array(buf: &mut Vec<u8>, name: &str, bytes: &[u8]) {
        nbt_tag_header(buf, 7, name);
        buf.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
        buf.extend_from_slice(bytes);
    }

    fn nbt_int_array(buf: &mut Vec<u8>, name: &str, vals: &[i32]) {
        nbt_tag_header(buf, 11, name);
        buf.extend_from_slice(&(vals.len() as i32).to_be_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    }

    fn nbt_long_array(buf: &mut Vec<u8>, name: &str, vals: &[i64]) {
        nbt_tag_header(buf, 12, name);
        buf.extend_from_slice(&(vals.len() as i32).to_be_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    }

    fn nbt_compound_start(buf: &mut Vec<u8>, name: &str) {
        nbt_tag_header(buf, 10, name);
    }

    fn nbt_compound_end(buf: &mut Vec<u8>) {
        buf.push(0);
    }

    fn nbt_list_start(buf: &mut Vec<u8>, name: &str, elem_tag: u8, len: i32) {
        nbt_tag_header(buf, 9, name);
        buf.push(elem_tag);
        buf.extend_from_slice(&len.to_be_bytes());
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("aetheris_test_{}_{name}", std::process::id()))
    }

    #[test]
    fn format_block_state_sorts_properties() {
        let mut props = AHashMap::new();
        props.insert("waterlogged".to_string(), NbtValue::String("false".into()));
        props.insert("facing".to_string(), NbtValue::String("north".into()));
        props.insert("half".to_string(), NbtValue::String("top".into()));

        let mut comp = AHashMap::new();
        comp.insert(
            "Name".to_string(),
            NbtValue::String("minecraft:oak_stairs".into()),
        );
        comp.insert("Properties".to_string(), NbtValue::Compound(props));

        let formatted = format_block_state_nbt(&NbtValue::Compound(comp));
        assert_eq!(
            formatted,
            "minecraft:oak_stairs[facing=north,half=top,waterlogged=false]"
        );
    }

    #[test]
    fn schematic_bounds_check_both_corners_before_expansion() {
        assert_eq!(schematic_volume([0; 3], [-2, 3, 4]).unwrap(), 24);
        assert!(schematic_volume([0; 3], [i64::MIN, 1, 1]).is_err());
        assert!(schematic_volume([0; 3], [10000; 3]).is_err());
        assert!(schematic_volume([-(1_i64 << 36), 0, 0], [-2, 1, 1]).is_err());
    }

    #[test]
    fn import_synthetic_schem_file() {
        let mut nbt = Vec::new();
        nbt_compound_start(&mut nbt, "Schematic");
        nbt_short(&mut nbt, "Width", 3);
        nbt_short(&mut nbt, "Height", 2);
        nbt_short(&mut nbt, "Length", 2);
        nbt_int_array(&mut nbt, "Offset", &[10, 20, -5]);

        nbt_compound_start(&mut nbt, "Palette");
        nbt_int(&mut nbt, "minecraft:air", 0);
        nbt_int(&mut nbt, "minecraft:stone", 1);
        nbt_int(&mut nbt, "minecraft:gold_block", 2);
        nbt_compound_end(&mut nbt);

        // Order: y -> z -> x (3 * 2 * 2 = 12 voxels)
        let block_data = [
            1u8, 0, 2, // y=0, z=0, x=0..2
            0, 1, 0, // y=0, z=1
            2, 0, 1, // y=1, z=0
            0, 0, 2, // y=1, z=1
        ];
        nbt_byte_array(&mut nbt, "BlockData", &block_data);
        nbt_compound_end(&mut nbt);

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&nbt).unwrap();
        let gz_bytes = gz.finish().unwrap();

        let path = temp_path("sample.schem");
        fs::write(&path, gz_bytes).unwrap();

        let mut reg = MaterialRegistry::new();
        let (world, bmin, bmax) = load_schem_file(&path, &mut reg).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(bmin, [10, 20, -5]);
        assert_eq!(bmax, [12, 21, -4]);
        assert_eq!(world.get_block(10, 20, -5), BlockId::STONE);
        assert_eq!(world.get_block(11, 20, -5), BlockId::AIR);
        assert_eq!(world.get_block(12, 20, -5), BlockId::GOLD_TRIM);
        assert_eq!(world.get_block(12, 21, -4), BlockId::GOLD_TRIM);
    }

    #[test]
    fn import_synthetic_litematic_file() {
        let mut nbt = Vec::new();
        nbt_compound_start(&mut nbt, "");
        nbt_compound_start(&mut nbt, "Regions");
        nbt_compound_start(&mut nbt, "Main");

        nbt_compound_start(&mut nbt, "Position");
        nbt_int(&mut nbt, "x", 4);
        nbt_int(&mut nbt, "y", -2);
        nbt_int(&mut nbt, "z", 8);
        nbt_compound_end(&mut nbt);

        nbt_compound_start(&mut nbt, "Size");
        nbt_int(&mut nbt, "x", 2);
        nbt_int(&mut nbt, "y", 2);
        nbt_int(&mut nbt, "z", 2);
        nbt_compound_end(&mut nbt);

        nbt_list_start(&mut nbt, "BlockStatePalette", 10, 3);
        nbt_string(&mut nbt, "Name", "minecraft:air");
        nbt_compound_end(&mut nbt);
        nbt_string(&mut nbt, "Name", "minecraft:stone");
        nbt_compound_end(&mut nbt);
        nbt_string(&mut nbt, "Name", "minecraft:oak_planks");
        nbt_compound_end(&mut nbt);

        // 8 voxels * 2 bits = 16 bits in 1 i64 word (index = (y * sz + z) * sx + x)
        let indices = [1u64, 0, 2, 1, 0, 2, 1, 2];
        let mut word = 0u64;
        for (i, &v) in indices.iter().enumerate() {
            word |= (v & 0x3) << (i * 2);
        }
        nbt_long_array(&mut nbt, "BlockStates", &[word as i64]);
        nbt_compound_end(&mut nbt); // Main
        nbt_compound_end(&mut nbt); // Regions
        nbt_compound_end(&mut nbt); // root

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&nbt).unwrap();
        let gz_bytes = gz.finish().unwrap();

        let path = temp_path("sample.litematic");
        fs::write(&path, gz_bytes).unwrap();

        let mut reg = MaterialRegistry::new();
        let (world, bmin, bmax) = load_litematic_file(&path, &mut reg).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(bmin, [4, -2, 8]);
        assert_eq!(bmax, [5, -1, 9]);
        assert_eq!(world.get_block(4, -2, 8), BlockId::STONE);
        assert_eq!(world.get_block(5, -2, 8), BlockId::AIR);
        assert_eq!(world.get_block(4, -2, 9), BlockId::TIMBER_PLANK);
        assert_eq!(world.get_block(5, -1, 9), BlockId::TIMBER_PLANK);
    }

    #[test]
    fn import_synthetic_mca_region_file() {
        let mut chunk_nbt = Vec::new();
        nbt_compound_start(&mut chunk_nbt, "");
        nbt_int(&mut chunk_nbt, "xPos", 0);
        nbt_int(&mut chunk_nbt, "zPos", 0);
        nbt_list_start(&mut chunk_nbt, "sections", 10, 1);
        nbt_byte(&mut chunk_nbt, "Y", 0);
        nbt_compound_start(&mut chunk_nbt, "block_states");
        nbt_list_start(&mut chunk_nbt, "palette", 10, 2);
        nbt_string(&mut chunk_nbt, "Name", "minecraft:air");
        nbt_compound_end(&mut chunk_nbt);
        nbt_string(&mut chunk_nbt, "Name", "minecraft:stone");
        nbt_compound_end(&mut chunk_nbt);
        // 4096 voxels, 4 bits each -> 16 voxels per i64 -> 256 longs. Set voxel 0 and voxel 17 to stone (1).
        let mut data = vec![0i64; 256];
        data[0] = 1i64; // idx 0 -> (x=0, y=0, z=0)
        data[1] = 1i64 << 4; // idx 17 -> (x=1, y=0, z=1)
        nbt_long_array(&mut chunk_nbt, "data", &data);
        nbt_compound_end(&mut chunk_nbt); // block_states
        nbt_compound_end(&mut chunk_nbt); // section 0
        nbt_compound_end(&mut chunk_nbt); // chunk root

        let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
        zenc.write_all(&chunk_nbt).unwrap();
        let compressed = zenc.finish().unwrap();

        let payload_len = (1 + compressed.len()) as u32;
        let total_chunk_bytes = 4 + payload_len as usize;
        let sectors_needed = total_chunk_bytes.div_ceil(4096);

        let mut mca = vec![0u8; (2 + sectors_needed) * 4096];
        // Location table entry 0: offset=2 sectors, count=sectors_needed
        let loc_entry = (2u32 << 8) | (sectors_needed as u32 & 0xFF);
        mca[0..4].copy_from_slice(&loc_entry.to_be_bytes());
        let off = 2 * 4096;
        mca[off..off + 4].copy_from_slice(&payload_len.to_be_bytes());
        mca[off + 4] = 2; // zlib
        mca[off + 5..off + 5 + compressed.len()].copy_from_slice(&compressed);

        let tmp = tempfile::tempdir().unwrap();
        let region = tmp.path().join("region");
        fs::create_dir(&region).unwrap();
        let path = region.join("r.0.0.mca");
        let out = tmp.path().join("world.aeth");
        fs::write(&path, []).unwrap();
        assert!(crate::convert_mca_dir_to_aeth(tmp.path(), &out).is_err());
        assert!(!out.exists());
        fs::write(&path, mca).unwrap();
        crate::convert_mca_dir_to_aeth(tmp.path(), &out).unwrap();
        let pack = out.join("lod_0.aethpack");
        let original = fs::read(&pack).unwrap();
        assert!(!original.is_empty());
        assert!(crate::convert_mca_dir_to_aeth(tmp.path(), &out).is_err());
        assert_eq!(fs::read(pack).unwrap(), original);

        let mut reg = MaterialRegistry::new();
        let (bricks, non_air) = import_mca_region_file(&path, &mut reg).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(non_air, 2);
        let b = bricks
            .get(&BrickCoord::new(0, 0, 0))
            .expect("brick (0,0,0)");
        assert_eq!(b.get(0, 0, 0), BlockId::STONE);
        assert_eq!(b.get(1, 0, 1), BlockId::STONE);
        assert_eq!(b.get(2, 0, 0), BlockId::AIR);
    }
}
