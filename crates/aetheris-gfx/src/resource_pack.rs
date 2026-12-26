//! Minecraft resource pack loader for LabPBR (`albedo`, `_n`, `_s`) texture overrides.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use crate::textures::{
    PbrTextureArrays, TEX_SIZE, TextureLayer, build_mip_chain_linear, build_mip_chain_normal,
    build_mip_chain_srgb, linear_to_srgb, srgb_to_linear, to_u8,
};

/// Canonical mapping from texture layer index (`1..=15`) to Minecraft block texture stem.
const LAYER_TEXTURE_STEMS: [(usize, &str); 15] = [
    (1, "stone"),
    (2, "stone_bricks"),
    (3, "quartz_block_side"),
    (4, "deepslate_tiles"),
    (5, "grass_block_top"),
    (6, "dirt"),
    (7, "oak_planks"),
    (8, "gold_block"),
    (9, "obsidian"),
    (10, "mossy_cobblestone"),
    (11, "glass"),
    (12, "water_still"),
    (13, "sea_lantern"),
    (14, "glowstone"),
    (15, "oak_leaves"),
];

#[derive(Copy, Clone, Eq, PartialEq)]
enum ResampleKind {
    Srgb,
    Normal,
    Linear,
}

/// Scans a Minecraft resource pack directory for `block/<stem>.png`, `<stem>_n.png`, and `<stem>_s.png`
/// overrides, resamples to `32x32`, rebuilds mip chains, and returns the count of
/// overridden texture maps.
pub fn load_resource_pack_overrides(
    pack_dir: &Path,
    arrays: &mut PbrTextureArrays,
) -> Result<usize, String> {
    if !pack_dir.exists() {
        return Err(format!(
            "resource pack directory does not exist: {}",
            pack_dir.display()
        ));
    }

    let Some(block_dir) = resolve_block_textures_dir(pack_dir) else {
        return Ok(0);
    };

    let mut overridden = 0usize;
    let extra = aetheris_core::block::extra_texture_stems()
        .enumerate()
        .map(|(i, name)| (aetheris_core::block::PLANT_START + i, name));
    for (layer_idx, stem) in LAYER_TEXTURE_STEMS
        .iter()
        .map(|&(i, s)| (i, s.to_owned()))
        .chain(extra)
    {
        if layer_idx >= arrays.albedo_layers.len()
            || layer_idx >= arrays.normal_layers.len()
            || layer_idx >= arrays.specular_layers.len()
        {
            return Err(format!(
                "PbrTextureArrays has insufficient layers for index {layer_idx}"
            ));
        }

        let albedo_path = block_dir.join(format!("{stem}.png"));
        if albedo_path.is_file() {
            let mip0 = load_and_resample_png(&albedo_path, ResampleKind::Srgb)?;
            arrays.albedo_layers[layer_idx] = TextureLayer {
                mips: build_mip_chain_srgb(mip0),
            };
            overridden += 1;
        }

        let normal_path = block_dir.join(format!("{stem}_n.png"));
        if normal_path.is_file() {
            let mip0 = load_and_resample_png(&normal_path, ResampleKind::Normal)?;
            arrays.normal_layers[layer_idx] = TextureLayer {
                mips: build_mip_chain_normal(mip0),
            };
            overridden += 1;
        }

        let specular_path = block_dir.join(format!("{stem}_s.png"));
        if specular_path.is_file() {
            let mip0 = load_and_resample_png(&specular_path, ResampleKind::Linear)?;
            arrays.specular_layers[layer_idx] = TextureLayer {
                mips: build_mip_chain_linear(mip0),
            };
            overridden += 1;
        }
    }

    Ok(overridden)
}

fn resolve_block_textures_dir(pack_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        pack_dir
            .join("assets")
            .join("minecraft")
            .join("textures")
            .join("block"),
        pack_dir.join("textures").join("block"),
        pack_dir.to_path_buf(),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

fn load_and_resample_png(path: &Path, kind: ResampleKind) -> Result<Vec<u8>, String> {
    let (rgba, width, height) = decode_png_rgba8(path)?;
    // Handle vertical animation strips (e.g. water_still.png) by taking the top square frame.
    let frame_h = if height > width { width } else { height };
    let frame_bytes = (width * frame_h * 4) as usize;
    let frame = &rgba[..frame_bytes];
    Ok(resample_to_tex_size(frame, width, frame_h, kind))
}

fn decode_png_rgba8(path: &Path) -> Result<(Vec<u8>, u32, u32), String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open PNG {}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("failed to read PNG header {}: {e}", path.display()))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("failed to decode PNG frame {}: {e}", path.display()))?;

    if info.width == 0 || info.height == 0 {
        return Err(format!("PNG {} has zero dimensions", path.display()));
    }

    let raw = &buf[..info.buffer_size()];
    let pixel_count = (info.width * info.height) as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in raw.as_chunks::<2>().0 {
                let g = chunk[0];
                out.extend_from_slice(&[g, g, g, chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(format!(
                "unexpected unexpanded indexed PNG in {}",
                path.display()
            ));
        }
    };

    Ok((rgba, info.width, info.height))
}

fn resample_to_tex_size(src: &[u8], src_w: u32, src_h: u32, kind: ResampleKind) -> Vec<u8> {
    if src_w == TEX_SIZE && src_h == TEX_SIZE {
        return src.to_vec();
    }

    let dst_len = (TEX_SIZE * TEX_SIZE * 4) as usize;
    let mut dst = vec![0u8; dst_len];

    if src_w >= TEX_SIZE && src_h >= TEX_SIZE {
        // Area-weighted box filter for clean downsampling.
        let scale_x = src_w as f32 / TEX_SIZE as f32;
        let scale_y = src_h as f32 / TEX_SIZE as f32;
        for dy in 0..TEX_SIZE {
            let sy0 = dy as f32 * scale_y;
            let sy1 = (dy + 1) as f32 * scale_y;
            let iy0 = sy0.floor() as u32;
            let iy1 = (sy1.ceil() as u32).min(src_h);
            for dx in 0..TEX_SIZE {
                let sx0 = dx as f32 * scale_x;
                let sx1 = (dx + 1) as f32 * scale_x;
                let ix0 = sx0.floor() as u32;
                let ix1 = (sx1.ceil() as u32).min(src_w);

                let mut acc = [0.0_f32; 4];
                let mut weight_sum = 0.0_f32;
                for sy in iy0..iy1 {
                    let wy = (sy1.min((sy + 1) as f32) - sy0.max(sy as f32)).max(0.0);
                    for sx in ix0..ix1 {
                        let wx = (sx1.min((sx + 1) as f32) - sx0.max(sx as f32)).max(0.0);
                        let w = wx * wy;
                        if w > 0.0 {
                            accumulate_sample(src, src_w, sx, sy, w, kind, &mut acc);
                            weight_sum += w;
                        }
                    }
                }
                let inv_w = if weight_sum > 0.0 {
                    1.0 / weight_sum
                } else {
                    1.0
                };
                write_filtered_pixel(&mut dst, dx, dy, acc, inv_w, kind);
            }
        }
    } else {
        // Wrapped bilinear filter for upsampling smaller packs (e.g. 16x16 -> 32x32).
        let w_i = src_w as i32;
        let h_i = src_h as i32;
        let scale_x = src_w as f32 / TEX_SIZE as f32;
        let scale_y = src_h as f32 / TEX_SIZE as f32;
        for dy in 0..TEX_SIZE {
            let fy = (dy as f32 + 0.5) * scale_y - 0.5;
            let y0 = fy.floor() as i32;
            let ty = fy - y0 as f32;
            let sy0 = y0.rem_euclid(h_i) as u32;
            let sy1 = (y0 + 1).rem_euclid(h_i) as u32;
            for dx in 0..TEX_SIZE {
                let fx = (dx as f32 + 0.5) * scale_x - 0.5;
                let x0 = fx.floor() as i32;
                let tx = fx - x0 as f32;
                let sx0 = x0.rem_euclid(w_i) as u32;
                let sx1 = (x0 + 1).rem_euclid(w_i) as u32;

                let mut acc = [0.0_f32; 4];
                accumulate_sample(
                    src,
                    src_w,
                    sx0,
                    sy0,
                    (1.0 - tx) * (1.0 - ty),
                    kind,
                    &mut acc,
                );
                accumulate_sample(src, src_w, sx1, sy0, tx * (1.0 - ty), kind, &mut acc);
                accumulate_sample(src, src_w, sx0, sy1, (1.0 - tx) * ty, kind, &mut acc);
                accumulate_sample(src, src_w, sx1, sy1, tx * ty, kind, &mut acc);
                write_filtered_pixel(&mut dst, dx, dy, acc, 1.0, kind);
            }
        }
    }

    dst
}

#[inline]
fn accumulate_sample(
    src: &[u8],
    src_w: u32,
    sx: u32,
    sy: u32,
    weight: f32,
    kind: ResampleKind,
    acc: &mut [f32; 4],
) {
    let si = ((sy * src_w + sx) * 4) as usize;
    match kind {
        ResampleKind::Srgb => {
            for c in 0..3 {
                acc[c] += srgb_to_linear(src[si + c] as f32 / 255.0) * weight;
            }
            acc[3] += (src[si + 3] as f32 / 255.0) * weight;
        }
        ResampleKind::Linear => {
            for c in 0..4 {
                acc[c] += (src[si + c] as f32 / 255.0) * weight;
            }
        }
        ResampleKind::Normal => {
            // Decode tangent-space normal vector and weight BA linearly.
            let nx = (src[si] as f32 / 255.0) * 2.0 - 1.0;
            let ny = (src[si + 1] as f32 / 255.0) * 2.0 - 1.0;
            acc[0] += nx * weight;
            acc[1] += ny * weight;
            acc[2] += (src[si + 2] as f32 / 255.0) * weight;
            acc[3] += (src[si + 3] as f32 / 255.0) * weight;
        }
    }
}

#[inline]
fn write_filtered_pixel(
    dst: &mut [u8],
    dx: u32,
    dy: u32,
    acc: [f32; 4],
    inv_w: f32,
    kind: ResampleKind,
) {
    let di = ((dy * TEX_SIZE + dx) * 4) as usize;
    match kind {
        ResampleKind::Srgb => {
            for c in 0..3 {
                dst[di + c] = to_u8(linear_to_srgb(acc[c] * inv_w));
            }
            dst[di + 3] = to_u8(acc[3] * inv_w);
        }
        ResampleKind::Linear => {
            for c in 0..4 {
                dst[di + c] = to_u8(acc[c] * inv_w);
            }
        }
        ResampleKind::Normal => {
            let nx = acc[0] * inv_w;
            let ny = acc[1] * inv_w;
            let nz = (1.0 - (nx * nx + ny * ny).min(1.0)).sqrt();
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            let (rx, ry) = if len > 1e-5 {
                (nx / len, ny / len)
            } else {
                (0.0, 0.0)
            };
            dst[di] = to_u8(rx * 0.5 + 0.5);
            dst[di + 1] = to_u8(ry * 0.5 + 0.5);
            dst[di + 2] = to_u8(acc[2] * inv_w);
            dst[di + 3] = to_u8(acc[3] * inv_w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textures::MIP_LEVELS;
    use std::io::BufWriter;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_test_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
        let file = File::create(path).expect("create test png");
        let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("write png header");
        writer.write_image_data(rgba).expect("write png data");
    }

    #[test]
    fn loads_stone_labpbr_triplet_and_resamples_to_32x32() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pack_dir = std::env::temp_dir().join(format!(
            "aetheris_pack_test_{}_{}",
            std::process::id(),
            nonce
        ));
        let block_dir = pack_dir
            .join("assets")
            .join("minecraft")
            .join("textures")
            .join("block");
        std::fs::create_dir_all(&block_dir).expect("create temp pack dir");

        let src_w = 16u32;
        let src_h = 16u32;
        let albedo_px = [140u8, 145, 150, 255].repeat((src_w * src_h) as usize);
        let normal_px = [128u8, 128, 240, 200].repeat((src_w * src_h) as usize);
        let spec_px = [64u8, 12, 42, 0].repeat((src_w * src_h) as usize);

        write_test_png(&block_dir.join("stone.png"), src_w, src_h, &albedo_px);
        write_test_png(&block_dir.join("stone_n.png"), src_w, src_h, &normal_px);
        write_test_png(&block_dir.join("stone_s.png"), src_w, src_h, &spec_px);

        let mut arrays = PbrTextureArrays::default();
        let count = load_resource_pack_overrides(&pack_dir, &mut arrays)
            .expect("load resource pack overrides");

        let _ = std::fs::remove_dir_all(&pack_dir);

        assert_eq!(count, 3);
        let expected_mip0_bytes = (TEX_SIZE * TEX_SIZE * 4) as usize;
        assert_eq!(arrays.albedo_layers[1].mips.len(), MIP_LEVELS as usize);
        assert_eq!(arrays.normal_layers[1].mips.len(), MIP_LEVELS as usize);
        assert_eq!(arrays.specular_layers[1].mips.len(), MIP_LEVELS as usize);
        assert_eq!(arrays.albedo_layers[1].mips[0].len(), expected_mip0_bytes);
        assert_eq!(arrays.normal_layers[1].mips[0].len(), expected_mip0_bytes);
        assert_eq!(arrays.specular_layers[1].mips[0].len(), expected_mip0_bytes);
        assert_eq!(
            &arrays.albedo_layers[1].mips[0][0..4],
            &[140, 145, 150, 255]
        );
        assert_eq!(&arrays.specular_layers[1].mips[0][0..4], &[64, 12, 42, 0]);
    }
}
