//! Procedural 32x32 LabPBR texture triplet synthesis (`albedo`, `_n`, `_s`) with CPU mipmaps.

use std::f32::consts::TAU;

use aetheris_core::{BlockId, MaterialRegistry, TexturePattern};

pub const TEX_SIZE: u32 = 32;
pub const MIP_LEVELS: u32 = 6; // 32, 16, 8, 4, 2, 1
const NUM_BASE_LAYERS: usize = 16;

const BASE_PATTERNS: [TexturePattern; NUM_BASE_LAYERS] = [
    TexturePattern::Empty,
    TexturePattern::StoneNoise,
    TexturePattern::BrickMortar,
    TexturePattern::MarbleVeins,
    TexturePattern::SlateShingles,
    TexturePattern::GrassTop,
    TexturePattern::DirtSpeckle,
    TexturePattern::WoodPlanks,
    TexturePattern::GoldFiligree,
    TexturePattern::ObsidianGlass,
    TexturePattern::MossyStone,
    TexturePattern::FrostedGlass,
    TexturePattern::WaterRipples,
    TexturePattern::CrystalFacets,
    TexturePattern::LanternLattice,
    TexturePattern::FoliageLeaf,
];

#[derive(Clone, Debug)]
pub struct TextureLayer {
    /// Mip levels `0..MIP_LEVELS` stored sequentially as RGBA8.
    pub mips: Vec<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct ProceduralTextureArray {
    pub layers: Vec<TextureLayer>,
}

impl ProceduralTextureArray {
    pub fn generate(registry: &MaterialRegistry) -> Self {
        Self {
            layers: PbrTextureArrays::generate(registry).albedo_layers,
        }
    }
}

/// Complete LabPBR texture triplet arrays for built-in and imported materials.
#[derive(Clone, Debug)]
pub struct PbrTextureArrays {
    /// `R8G8B8A8_SRGB` albedo layers.
    pub albedo_layers: Vec<TextureLayer>,
    /// `R8G8B8A8_UNORM` LabPBR `_n` layers (`R = nx*0.5+0.5, G = ny*0.5+0.5, B = baked_ao, A = height`).
    pub normal_layers: Vec<TextureLayer>,
    /// `R8G8B8A8_UNORM` LabPBR `_s` layers (`R = perceptual_smoothness, G = F0_or_metalness, B = porosity_sss, A = emissive`).
    pub specular_layers: Vec<TextureLayer>,
}

impl Default for PbrTextureArrays {
    fn default() -> Self {
        Self::generate(&MaterialRegistry::new())
    }
}

impl PbrTextureArrays {
    /// Synthesize 32x32 LabPBR layers with 6 mip levels.
    pub fn generate(registry: &MaterialRegistry) -> Self {
        let mut albedo_layers = Vec::with_capacity(NUM_BASE_LAYERS);
        let mut normal_layers = Vec::with_capacity(NUM_BASE_LAYERS);
        let mut specular_layers = Vec::with_capacity(NUM_BASE_LAYERS);

        for (layer_idx, &fallback_pattern) in BASE_PATTERNS.iter().enumerate() {
            let pattern = if layer_idx < registry.len() {
                registry.get(BlockId(layer_idx as u16)).pattern_kind
            } else {
                fallback_pattern
            };
            let (albedo_mip0, height, strength, spec_mip0) = synthesize_pattern_pbr(pattern);
            let normal_mip0 = build_normal_map(&height, strength);

            albedo_layers.push(TextureLayer {
                mips: build_mip_chain_srgb(albedo_mip0),
            });
            normal_layers.push(TextureLayer {
                mips: build_mip_chain_normal(normal_mip0),
            });
            specular_layers.push(TextureLayer {
                mips: build_mip_chain_linear(spec_mip0),
            });
        }

        for (i, stem) in aetheris_core::block::extra_texture_stems().enumerate() {
            let mut albedo = Vec::new();
            for y in 0..TEX_SIZE {
                for x in 0..TEX_SIZE {
                    let pixel = if i < aetheris_core::block::PLANTS.len() {
                        plant_pixel(&stem, (x / 2) as i32, (y / 2) as i32)
                    } else {
                        wood_pixel(&stem, x, y)
                    };
                    albedo.extend_from_slice(&pixel);
                }
            }
            let pixels = (TEX_SIZE * TEX_SIZE) as usize;
            albedo_layers.push(TextureLayer {
                mips: build_mip_chain_srgb(albedo),
            });
            normal_layers.push(TextureLayer {
                mips: build_mip_chain_normal([128, 128, 255, 128].repeat(pixels)),
            });
            specular_layers.push(TextureLayer {
                mips: build_mip_chain_linear([0, 10, 0, 255].repeat(pixels)),
            });
        }
        Self {
            albedo_layers,
            normal_layers,
            specular_layers,
        }
    }
}

fn wood_pixel(stem: &str, x: u32, y: u32) -> [u8; 4] {
    let end = stem.ends_with("_top");
    let smooth = stem.starts_with("stripped_");
    let species = stem.trim_start_matches("stripped_");
    let (bark, heart) = match species.split_once("_log").map_or(species, |(s, _)| s) {
        "birch" => ([221, 217, 198], [222, 203, 146]),
        "spruce" => ([71, 48, 33], [158, 115, 73]),
        "dark_oak" => ([61, 42, 29], [111, 75, 46]),
        "jungle" => ([94, 83, 47], [190, 140, 87]),
        "acacia" => ([110, 103, 92], [196, 100, 54]),
        "cherry" => ([62, 39, 50], [226, 166, 155]),
        "mangrove" => ([82, 68, 53], [159, 72, 61]),
        "pale_oak" => ([99, 93, 91], [220, 214, 209]),
        s if s.starts_with("crimson_") => ([87, 22, 47], [150, 54, 76]),
        s if s.starts_with("warped_") => ([35, 77, 78], [53, 146, 134]),
        _ => ([107, 82, 50], [190, 152, 95]),
    };
    let grain = hash2d(x / 2, y / 9, 73);
    let noise = hash2d(x, y, 59);
    let radius = (x as f32 - 15.5).hypot(y as f32 - 15.5);
    let (rgb, scale) = if end && (radius < 14.0 || smooth) {
        let ring = (radius * 1.65 + noise * 0.8).cos();
        (heart, 0.93 + ring * 0.14 + noise * 0.07)
    } else if smooth {
        (heart, 0.85 + grain * 0.17 + noise * 0.1)
    } else if species.starts_with("birch_") {
        (
            bark,
            if hash2d(x / 8, y, 15) > 0.88 {
                0.24
            } else {
                0.88 + noise * 0.12
            },
        )
    } else {
        (
            bark,
            0.54 + grain * 0.55 + noise * 0.19 + hash2d(x, 0, 9) * 0.22,
        )
    };
    let [r, g, b] = rgb.map(|c| (c as f32 * scale) as u8);
    [r, g, b, 255]
}

fn plant_pixel(stem: &str, x: i32, y: i32) -> [u8; 4] {
    let name = stem.trim_end_matches("_bottom").trim_end_matches("_top");
    let bottom = stem.ends_with("_bottom");
    let top = stem.ends_with("_top");
    let dx = x - 8;
    let green = if dx < 0 {
        [69, 143, 45, 255]
    } else {
        [124, 183, 58, 255]
    };
    if matches!(name, "short_grass" | "tall_grass" | "fern" | "large_fern") {
        let h = 15 - y;
        for blade in -3_i32..=3 {
            if (bottom || h < 8 + (blade * 5).rem_euclid(8))
                && (dx - blade * (10 + h) / 12).abs() <= i32::from(h < 5)
            {
                return green;
            }
        }
    } else {
        let color = match name {
            "poppy" | "rose_bush" | "red_tulip" => [242, 44, 43],
            "dandelion" | "sunflower" | "wildflowers" => [255, 202, 25],
            "blue_orchid" => [59, 204, 255],
            "cornflower" => [68, 113, 246],
            "peony" | "pink_tulip" | "pink_petals" => [255, 149, 188],
            "lilac" | "allium" | "pitcher_plant" => [202, 113, 231],
            "orange_tulip" | "torchflower" | "open_eyeblossom" => [255, 124, 27],
            "wither_rose" | "closed_eyeblossom" => [86, 61, 83],
            _ => [250, 247, 233],
        };
        let dy = y - if top { 6 } else { 5 };
        let r2 = dx * dx + dy * dy;
        let tulip = name.ends_with("_tulip");
        let petal = if tulip {
            dx.abs() <= 3
                && dy.abs() <= 3
                && !(dy == -3 && dx.abs() == 1)
                && !(dy == 3 && dx.abs() > 1)
        } else {
            let radius = if name == "sunflower" { 6 } else { 4 };
            r2 <= radius * radius
                && (dx.abs() <= 1 || dy.abs() <= 1 || (dx.abs() - dy.abs()).abs() <= 1)
        };
        if !bottom && petal {
            if !tulip && r2 <= if name == "sunflower" { 9 } else { 2 } {
                return if matches!(name, "poppy" | "sunflower") {
                    [93, 50, 21, 255]
                } else {
                    [255, 172, 26, 255]
                };
            }
            let [r, g, b] = color.map(|c| {
                if dy > 0 {
                    (c as f32 * 0.8) as u8
                } else {
                    c as u8
                }
            });
            return [r, g, b, 255];
        }
        if (bottom || dy >= 0)
            && ((-1..=0).contains(&dx)
                || ((y + dx.abs() - 14).abs() <= 1 && dx.abs() <= 5)
                || (bottom && (y + dx.abs() - 7).abs() <= 1 && dx.abs() <= 4))
        {
            return green;
        }
    }
    [0; 4]
}

#[inline]
fn hash2d(x: u32, y: u32, seed: u32) -> f32 {
    let wx = x % TEX_SIZE;
    let wy = y % TEX_SIZE;
    let mut n = wx
        .wrapping_mul(374761393)
        .wrapping_add(wy.wrapping_mul(668265263))
        .wrapping_add(seed.wrapping_mul(2147483647));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    let bits = n ^ (n >> 16);
    (bits & 0xFFFF) as f32 / 65535.0
}

#[inline]
pub(crate) fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn normal_strength(kind: TexturePattern) -> f32 {
    match kind {
        TexturePattern::Empty => 0.0,
        TexturePattern::StoneNoise => 1.15,
        TexturePattern::BrickMortar => 1.85,
        TexturePattern::MarbleVeins => 1.45,
        TexturePattern::SlateShingles => 1.85,
        TexturePattern::GrassTop => 1.50,
        TexturePattern::DirtSpeckle => 1.45,
        TexturePattern::WoodPlanks => 1.75,
        TexturePattern::GoldFiligree => 2.10,
        TexturePattern::ObsidianGlass => 1.65,
        TexturePattern::MossyStone => 1.75,
        TexturePattern::FrostedGlass => 1.35,
        TexturePattern::WaterRipples => 1.20,
        TexturePattern::CrystalFacets => 2.00,
        TexturePattern::LanternLattice => 2.10,
        TexturePattern::FoliageLeaf => 1.65,
    }
}

/// Synthesizes `32x32` RGBA8 albedo, `32x32` heightfield `[0..1]`, normal strength, and RGBA8 `_s` map.
fn synthesize_pattern_pbr(kind: TexturePattern) -> (Vec<u8>, Vec<f32>, f32, Vec<u8>) {
    let n = TEX_SIZE as usize;
    let mut albedo = vec![255u8; n * n * 4];
    let mut height = vec![0.5_f32; n * n];
    let mut spec = vec![0u8; n * n * 4];
    let inv_size = 1.0 / TEX_SIZE as f32;

    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let n0 = hash2d(x, y, 1);
            let n1 = hash2d(x / 2, y / 2, 7);
            let n2 = hash2d(x / 4, y / 4, 19);
            let u = x as f32 * inv_size;
            let v_coord = y as f32 * inv_size;

            // Output tuples: rgb [0..1], height [0..1], (smoothness, f0_or_metal_u8, porosity_sss_u8, emissive_u8)
            let (rgb, h, s_rgba): ([f32; 3], f32, [u8; 4]) = match kind {
                TexturePattern::Empty => ([1.0, 1.0, 1.0], 0.5, [0, 10, 0, 0]),

                TexturePattern::StoneNoise => {
                    let strata = ((v_coord * TAU * 3.0) + n2 * 1.4).sin() * 0.04;
                    let val = 0.80 + 0.11 * n0 + 0.07 * n1 + strata;
                    let h_val = (0.48 + 0.24 * n1 + 0.14 * n0 + strata * 1.5).clamp(0.15, 0.90);
                    (
                        [val, val, val * 1.02],
                        h_val,
                        [to_u8(0.12 + 0.06 * n1), 12, 42, 0],
                    )
                }

                TexturePattern::BrickMortar => {
                    let row = y / 8;
                    let off = if row % 2 == 1 { 8 } else { 0 };
                    let bx = (x + off) % 16;
                    let by = y % 8;
                    let is_mortar = by == 0 || bx == 0;
                    let is_bevel = !is_mortar && (by == 1 || by == 7 || bx == 1 || bx == 15);
                    if is_mortar {
                        let m = 0.66 + 0.06 * n0;
                        (
                            [m, m * 0.99, m * 0.96],
                            0.14 + 0.04 * n0,
                            [to_u8(0.10), 10, 52, 0],
                        )
                    } else {
                        let block_var = hash2d((x + off) / 16, row, 13);
                        let bevel_mul = if is_bevel { 0.93 } else { 1.0 };
                        let val = (0.85 + 0.09 * block_var + 0.06 * n0) * bevel_mul;
                        let h_base = if is_bevel { 0.64 } else { 0.88 };
                        let h_val = h_base + 0.06 * block_var + 0.05 * (n0 - 0.5);
                        (
                            [val, val * 0.99, val * 0.97],
                            h_val.clamp(0.1, 1.0),
                            [to_u8(0.22 + 0.06 * block_var), 13, 34, 0],
                        )
                    }
                }

                TexturePattern::MarbleVeins => {
                    let border = x == 0 || y == 0;
                    let bevel = !border && (x == 1 || y == 1 || x == 31 || y == 31);
                    let wave = ((u * 2.0 + v_coord * 1.0) * TAU + n2 * 1.8 + n1 * 0.6)
                        .sin()
                        .abs();
                    let vein = (1.0 - wave).powf(5.0);
                    let val = if border {
                        0.74
                    } else if bevel {
                        0.88 - 0.10 * vein
                    } else {
                        0.96 - 0.20 * vein - 0.03 * n0
                    };
                    let h_val = if border {
                        0.26
                    } else if bevel {
                        0.66
                    } else {
                        0.88 - 0.05 * vein + 0.02 * (n0 - 0.5)
                    };
                    let smooth = if border { 0.28 } else { 0.62 - 0.08 * vein };
                    (
                        [val, val * 0.99, val * 0.98],
                        h_val,
                        [to_u8(smooth), 15, 12, 0],
                    )
                }

                TexturePattern::SlateShingles => {
                    let row = y / 8;
                    let off = if row % 2 == 1 { 4 } else { 0 };
                    let sx = (x + off) % 8;
                    let sy = y % 8;
                    let overlap_lip = sy == 7;
                    let side_gap = sx == 0;
                    let tile_var = hash2d((x + off) / 8, row, 31);
                    let val = if overlap_lip {
                        0.62 + 0.06 * n0
                    } else if side_gap {
                        0.68 + 0.06 * n0
                    } else {
                        0.82 + 0.10 * tile_var + 0.07 * n0
                    };
                    // Sloping shingle profile dropping sharply at bottom overlap edge
                    let h_val = if overlap_lip {
                        0.20
                    } else if side_gap {
                        0.24
                    } else {
                        0.48 + (sy as f32 / 6.0) * 0.42 + 0.05 * (n0 - 0.5)
                    };
                    (
                        [val * 0.95, val * 0.98, val * 1.05],
                        h_val.clamp(0.1, 1.0),
                        [to_u8(0.38 + 0.06 * tile_var), 14, 22, 0],
                    )
                }

                TexturePattern::GrassTop => {
                    let blade_dir = hash2d(x, y / 2, 41);
                    let blade = 0.76 + 0.14 * n0 + 0.10 * blade_dir;
                    let h_val = 0.34 + 0.42 * blade_dir + 0.22 * n0;
                    (
                        [blade * 0.92, blade, blade * 0.87],
                        h_val.clamp(0.1, 1.0),
                        [to_u8(0.10 + 0.08 * blade_dir), 11, 48, 0],
                    )
                }

                TexturePattern::DirtSpeckle => {
                    let pebble = n0 > 0.87;
                    let val = if pebble {
                        0.72 + 0.08 * n1
                    } else {
                        0.82 + 0.12 * n1 + 0.06 * n0
                    };
                    let h_val = if pebble {
                        0.82
                    } else {
                        0.34 + 0.32 * n1 + 0.16 * n0
                    };
                    (
                        [val, val * 0.95, val * 0.90],
                        h_val.clamp(0.1, 1.0),
                        [to_u8(0.06 + 0.05 * n1), 10, 58, 0],
                    )
                }

                TexturePattern::WoodPlanks => {
                    let row = y / 8;
                    let py = y % 8;
                    let joint_x = if row % 2 == 0 { 0 } else { 16 };
                    let seam = py == 0 || x == joint_x;
                    let chamfer = !seam && (py == 1 || py == 7);
                    let grain = ((v_coord * TAU * 8.0 + hash2d(x / 4, y, 21) * 2.5).sin() * 0.05)
                        + 0.87
                        + 0.08 * hash2d(x / 4, row, 29);
                    let peg = (py == 4) && ((x + 32 - joint_x) % 16 == 2);
                    if seam {
                        ([0.56, 0.50, 0.44], 0.18, [to_u8(0.12), 10, 38, 0])
                    } else if peg {
                        ([0.62, 0.56, 0.50], 0.62, [to_u8(0.24), 12, 28, 0])
                    } else {
                        let mul = if chamfer { 0.92 } else { 1.0 };
                        let val = grain * mul;
                        let h_base = if chamfer { 0.68 } else { 0.86 };
                        let h_val = h_base + 0.08 * (grain - 0.87);
                        (
                            [val, val * 0.96, val * 0.91],
                            h_val.clamp(0.1, 1.0),
                            [to_u8(0.26 + 0.06 * n1), 12, 28, 0],
                        )
                    }
                }

                TexturePattern::GoldFiligree => {
                    let dx = (x as f32 - 15.5).abs();
                    let dy = (y as f32 - 15.5).abs();
                    let manhattan = dx + dy;
                    let outer_rim = x <= 1 || y <= 1 || x >= 30 || y >= 30;
                    let groove = !outer_rim && (x == 3 || y == 3 || x == 28 || y == 28);
                    let inner_frame = !outer_rim
                        && !groove
                        && ((x == 5 || x == 26) && (5..=26).contains(&y)
                            || (y == 5 || y == 26) && (5..=26).contains(&x));
                    let medallion = (7.5..=9.5).contains(&manhattan) || manhattan <= 3.0;
                    let corner_scroll =
                        dx >= 7.5 && dy >= 7.5 && (dx - dy).abs() <= 1.2 && dx <= 11.5;

                    let raised = outer_rim || inner_frame || medallion || corner_scroll;
                    let val = if groove {
                        0.74
                    } else if raised {
                        0.98 - 0.04 * n0
                    } else {
                        0.87 + 0.05 * n0
                    };
                    let h_val = if groove {
                        0.20
                    } else if outer_rim || medallion {
                        0.94
                    } else if inner_frame || corner_scroll {
                        0.86
                    } else {
                        0.44 + 0.04 * n0
                    };
                    let smooth = if groove {
                        0.56
                    } else if raised {
                        0.84
                    } else {
                        0.76
                    };
                    (
                        [val, val * 0.97, val * 0.88],
                        h_val,
                        [to_u8(smooth), 232, 0, 0], // LabPBR metallic gold (>= 230)
                    )
                }

                TexturePattern::ObsidianGlass => {
                    let wave = ((u * 3.0 - v_coord * 2.0) * TAU + n2 * 2.2).sin();
                    let ridge = wave.abs() < 0.22;
                    let val = if ridge {
                        0.94
                    } else {
                        0.74 + 0.16 * (n0 * n1) + 0.06 * wave.abs()
                    };
                    let h_val = if ridge {
                        0.88
                    } else {
                        0.40 + 0.34 * wave.abs() + 0.10 * n1
                    };
                    let smooth = if ridge { 0.42 } else { 0.72 + 0.08 * n1 };
                    (
                        [val * 0.96, val * 0.92, val * 1.06],
                        h_val.clamp(0.1, 1.0),
                        [to_u8(smooth), 18, 0, 0],
                    )
                }

                TexturePattern::MossyStone => {
                    let cell_x = x / 8;
                    let cell_y = y / 8;
                    let lx = x % 8;
                    let ly = y % 8;
                    let edge = lx == 0 || ly == 0;
                    let moss_patch = hash2d(cell_x, cell_y, 53) * 0.55 + n1 * 0.45;
                    let is_moss = (edge && moss_patch > 0.35) || moss_patch > 0.58;
                    let stone_var = hash2d(cell_x, cell_y, 61);
                    if is_moss {
                        let v = 0.74 + 0.18 * n0;
                        let h_val = 0.56 + 0.28 * n0 + 0.08 * n1;
                        (
                            [v * 0.84, v * 1.04, v * 0.78],
                            h_val.clamp(0.1, 1.0),
                            [to_u8(0.10), 11, 58, 0],
                        )
                    } else if edge {
                        let v = 0.66 + 0.06 * n0;
                        ([v, v * 0.99, v * 0.97], 0.22, [to_u8(0.14), 11, 46, 0])
                    } else {
                        let v = 0.80 + 0.10 * stone_var + 0.08 * n0;
                        let h_val = 0.68 + 0.20 * stone_var + 0.08 * (n0 - 0.5);
                        (
                            [v, v * 1.01, v * 0.99],
                            h_val.clamp(0.1, 1.0),
                            [to_u8(0.20), 13, 36, 0],
                        )
                    }
                }

                TexturePattern::FrostedGlass => {
                    let frame = x <= 1 || y <= 1 || x >= 30 || y >= 30;
                    let bevel = !frame && (x == 2 || y == 2 || x == 29 || y == 29);
                    let sheen = ((x + y) % 11 == 0)
                        || ((x + y) % 11 == 1 && (x as i32 - y as i32).abs() < 12);
                    if frame {
                        ([0.72, 0.76, 0.80], 0.88, [to_u8(0.45), 16, 0, 0])
                    } else if bevel {
                        ([0.84, 0.88, 0.92], 0.64, [to_u8(0.75), 16, 0, 0])
                    } else {
                        let val = if sheen { 1.0 } else { 0.88 + 0.04 * n0 };
                        let h_val = 0.44 + 0.03 * n0;
                        (
                            [val * 0.95, val * 0.99, val],
                            h_val,
                            [to_u8(0.92), 16, 0, 0],
                        )
                    }
                }

                TexturePattern::WaterRipples => {
                    let w1 = (u * TAU * 2.0 + v_coord * TAU * 1.0).sin();
                    let w2 = (u * TAU * 1.0 - v_coord * TAU * 3.0).cos();
                    let ripple = 0.5 + 0.25 * w1 + 0.25 * w2;
                    let val = 0.84 + 0.14 * ripple;
                    let h_val = 0.32 + 0.36 * ripple;
                    ([val * 0.90, val * 0.97, val], h_val, [to_u8(0.94), 6, 0, 0])
                }

                TexturePattern::CrystalFacets => {
                    let dx = (x as f32 - 15.5).abs();
                    let dy = (y as f32 - 15.5).abs();
                    let manhattan = dx + dy;
                    let rim = x <= 1 || y <= 1 || x >= 30 || y >= 30;
                    let diag = (dx - dy).abs() <= 1.5;
                    let core = manhattan <= 9.5;
                    let val = if rim {
                        0.76 + 0.06 * n0
                    } else if core || diag {
                        0.98
                    } else {
                        0.84 + 0.08 * n0
                    };
                    let h_val = if rim {
                        0.42
                    } else {
                        (0.94 - manhattan * 0.025 + if diag { 0.08 } else { 0.0 }).clamp(0.25, 1.0)
                    };
                    let emis = if rim {
                        70
                    } else if core {
                        240
                    } else if diag {
                        205
                    } else {
                        155
                    };
                    ([val * 0.92, val, val], h_val, [to_u8(0.84), 20, 90, emis])
                }

                TexturePattern::LanternLattice => {
                    let outer_bar = x <= 2 || y <= 2 || x >= 29 || y >= 29;
                    let cross_bar = x == 15 || x == 16 || y == 15 || y == 16;
                    let stud = (x == 1 || x == 30) && (y == 1 || y == 30);
                    if outer_bar || cross_bar {
                        let v = if stud { 0.55 } else { 0.40 + 0.05 * n0 };
                        let h_val = if stud { 0.98 } else { 0.88 + 0.04 * n0 };
                        // Iron lattice frame: metallic (G >= 230), non-emissive (A = 0)
                        ([v, v * 0.94, v * 0.86], h_val, [to_u8(0.50), 230, 0, 0])
                    } else {
                        let px = ((x % 16) as f32 - 8.5).abs() / 6.0;
                        let py = ((y % 16) as f32 - 8.5).abs() / 6.0;
                        let dist = (px * px + py * py).sqrt().clamp(0.0, 1.0);
                        let glow = 1.0 - dist * 0.18;
                        let emis = to_u8(0.96 - dist * 0.22);
                        (
                            [glow, glow * 0.95, glow * 0.82],
                            0.30 + 0.06 * (1.0 - dist),
                            [to_u8(0.62), 14, 0, emis],
                        )
                    }
                }

                TexturePattern::FoliageLeaf => {
                    let cluster = hash2d(x / 3, y / 3, 71);
                    let vein = ((x + y) % 5 == 0) && cluster > 0.28;
                    let gap = n0 < 0.14 || cluster < 0.16;
                    if gap {
                        (
                            [0.52, 0.60, 0.48],
                            0.18 + 0.06 * n0,
                            [to_u8(0.14), 11, 95, 0],
                        )
                    } else {
                        let v = if vein {
                            0.98
                        } else {
                            0.82 + 0.14 * cluster + 0.06 * n0
                        };
                        let h_val = if vein {
                            0.88
                        } else {
                            0.54 + 0.30 * cluster + 0.10 * n0
                        };
                        (
                            [v * 0.88, v, v * 0.84],
                            h_val.clamp(0.1, 1.0),
                            [to_u8(0.24), 12, 115, 0],
                        )
                    }
                }
            };

            let p_idx = (y * TEX_SIZE + x) as usize;
            height[p_idx] = h;

            let idx = p_idx * 4;
            albedo[idx] = to_u8(rgb[0]);
            albedo[idx + 1] = to_u8(rgb[1]);
            albedo[idx + 2] = to_u8(rgb[2]);
            albedo[idx + 3] = 255;

            spec[idx] = s_rgba[0];
            spec[idx + 1] = s_rgba[1];
            spec[idx + 2] = s_rgba[2];
            spec[idx + 3] = s_rgba[3];
        }
    }

    (albedo, height, normal_strength(kind), spec)
}

/// Derives LabPBR `_n` map via wrapped central differences on a `32x32` heightfield.
fn build_normal_map(height: &[f32], strength: f32) -> Vec<u8> {
    let n = TEX_SIZE as usize;
    let mut out = vec![255u8; n * n * 4];
    let size_i = TEX_SIZE as i32;

    let h_at = |x: i32, y: i32| -> f32 {
        let wx = x.rem_euclid(size_i) as usize;
        let wy = y.rem_euclid(size_i) as usize;
        height[wy * n + wx]
    };

    for y in 0..n {
        for x in 0..n {
            let ix = x as i32;
            let iy = y as i32;
            let hl = h_at(ix - 1, iy);
            let hr = h_at(ix + 1, iy);
            let hu = h_at(ix, iy - 1);
            let hd = h_at(ix, iy + 1);

            let mut nx = (hl - hr) * strength;
            let mut ny = (hu - hd) * strength;
            let xy_sq = nx * nx + ny * ny;
            let nz = if xy_sq <= 1.0 {
                (1.0 - xy_sq).sqrt()
            } else {
                let inv = 1.0 / xy_sq.sqrt();
                nx *= inv;
                ny *= inv;
                0.0
            };
            let norm = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
            nx /= norm;
            ny /= norm;

            let hc = height[y * n + x];
            let avg_ring = (hl
                + hr
                + hu
                + hd
                + h_at(ix - 1, iy - 1)
                + h_at(ix + 1, iy - 1)
                + h_at(ix - 1, iy + 1)
                + h_at(ix + 1, iy + 1))
                * 0.125;
            let cavity = (avg_ring - hc).max(0.0);
            let baked_ao = (1.0 - cavity * 2.2 - (0.5 - hc).max(0.0) * 0.30).clamp(0.30, 1.0);

            let idx = (y * n + x) * 4;
            out[idx] = to_u8(nx * 0.5 + 0.5);
            out[idx + 1] = to_u8(ny * 0.5 + 0.5);
            out[idx + 2] = to_u8(baked_ao);
            out[idx + 3] = to_u8(hc);
        }
    }
    out
}

/// Build an sRGB-aware 6-level mip chain (`32x32` down to `1x1`) for albedo textures.
pub fn build_mip_chain_srgb(mip0: Vec<u8>) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(MIP_LEVELS as usize);
    mips.push(mip0);
    let mut size = TEX_SIZE;
    for _ in 1..MIP_LEVELS {
        let prev = mips.last().unwrap();
        let next_size = (size / 2).max(1);
        let mut next = vec![255u8; (next_size * next_size * 4) as usize];
        for y in 0..next_size {
            for x in 0..next_size {
                let mut acc = [0.0_f32; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(size - 1);
                        let sy = (y * 2 + dy).min(size - 1);
                        let si = ((sy * size + sx) * 4) as usize;
                        for c in 0..3 {
                            acc[c] += srgb_to_linear(prev[si + c] as f32 / 255.0);
                        }
                        acc[3] += prev[si + 3] as f32 / 255.0;
                    }
                }
                let di = ((y * next_size + x) * 4) as usize;
                for c in 0..3 {
                    next[di + c] = to_u8(linear_to_srgb(acc[c] * 0.25));
                }
                next[di + 3] = to_u8(acc[3] * 0.25);
            }
        }
        mips.push(next);
        size = next_size;
    }
    mips
}

/// Build a linear-space 6-level mip chain (`32x32` down to `1x1`) for LabPBR `_s` textures.
pub fn build_mip_chain_linear(mip0: Vec<u8>) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(MIP_LEVELS as usize);
    mips.push(mip0);
    let mut size = TEX_SIZE;
    for _ in 1..MIP_LEVELS {
        let prev = mips.last().unwrap();
        let next_size = (size / 2).max(1);
        let mut next = vec![0u8; (next_size * next_size * 4) as usize];
        for y in 0..next_size {
            for x in 0..next_size {
                let mut acc = [0.0_f32; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(size - 1);
                        let sy = (y * 2 + dy).min(size - 1);
                        let si = ((sy * size + sx) * 4) as usize;
                        for c in 0..4 {
                            acc[c] += prev[si + c] as f32 / 255.0;
                        }
                    }
                }
                let di = ((y * next_size + x) * 4) as usize;
                for c in 0..4 {
                    next[di + c] = to_u8(acc[c] * 0.25);
                }
            }
        }
        mips.push(next);
        size = next_size;
    }
    mips
}

/// Build a renormalized 6-level mip chain (`32x32` down to `1x1`) for LabPBR `_n` textures.
pub fn build_mip_chain_normal(mip0: Vec<u8>) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(MIP_LEVELS as usize);
    mips.push(mip0);
    let mut size = TEX_SIZE;
    for _ in 1..MIP_LEVELS {
        let prev = mips.last().unwrap();
        let next_size = (size / 2).max(1);
        let mut next = vec![255u8; (next_size * next_size * 4) as usize];
        for y in 0..next_size {
            for x in 0..next_size {
                let mut n_acc = [0.0_f32; 3];
                let mut ao_acc = 0.0_f32;
                let mut h_acc = 0.0_f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(size - 1);
                        let sy = (y * 2 + dy).min(size - 1);
                        let si = ((sy * size + sx) * 4) as usize;
                        let nx = (prev[si] as f32 / 255.0) * 2.0 - 1.0;
                        let ny = (prev[si + 1] as f32 / 255.0) * 2.0 - 1.0;
                        let nz = (1.0 - (nx * nx + ny * ny).min(1.0)).sqrt();
                        n_acc[0] += nx;
                        n_acc[1] += ny;
                        n_acc[2] += nz;
                        ao_acc += prev[si + 2] as f32 / 255.0;
                        h_acc += prev[si + 3] as f32 / 255.0;
                    }
                }
                let len = (n_acc[0] * n_acc[0] + n_acc[1] * n_acc[1] + n_acc[2] * n_acc[2]).sqrt();
                let (nx, ny) = if len > 1e-5 {
                    (n_acc[0] / len, n_acc[1] / len)
                } else {
                    (0.0, 0.0)
                };
                let di = ((y * next_size + x) * 4) as usize;
                next[di] = to_u8(nx * 0.5 + 0.5);
                next[di + 1] = to_u8(ny * 0.5 + 0.5);
                next[di + 2] = to_u8(ao_acc * 0.25);
                next[di + 3] = to_u8(h_acc * 0.25);
            }
        }
        mips.push(next);
        size = next_size;
    }
    mips
}
