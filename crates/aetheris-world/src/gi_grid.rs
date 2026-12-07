//! Coarse 64^3 world-anchored Global Illumination radiance + occupancy grid
//! for emissive block injection and soft downward skylight spill.

use crate::brick::Brick;
use crate::lod::LodCoord;
use crate::stream::AethStreamWorld;
use aetheris_core::{BRICK_SIZE, BlockId, BrickCoord};
use ahash::AHashMap;
use glam::DVec3;
use std::sync::Arc;

/// Side length of the coarse 3D GI volume along each axis.
pub const GI_GRID_DIM: usize = 64;
/// Total cell count (`64 * 64 * 64 = 262_144`).
pub const GI_GRID_CELLS: usize = GI_GRID_DIM * GI_GRID_DIM * GI_GRID_DIM;

/// Coarse 64^3 GI radiance and albedo/occupancy volume ready for 3D GPU texture upload
/// (`R16G16B16A16_SFLOAT` + `R8G8B8A8_UNORM`).
#[derive(Clone, Debug)]
pub struct CoarseGiVolume {
    pub origin_world: DVec3,
    pub span_m: f32,
    pub radiance_rgba16f: Vec<[u16; 4]>,
    pub albedo_occ_rgba8: Vec<[u8; 4]>,
}

/// Convert an IEEE-754 `f32` into an IEEE-754 binary16 (`f16`) bit pattern
/// suitable for uploading to `VK_FORMAT_R16G16B16A16_SFLOAT`.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits >= 0x7F80_0000 {
        let nan_payload = if abs_bits > 0x7F80_0000 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_payload;
    }
    if abs_bits >= 0x4780_0000 {
        return sign | 0x7C00;
    }
    if abs_bits < 0x3300_0000 {
        return sign;
    }

    let exp = ((abs_bits >> 23) as i32) - 127;
    let mant = abs_bits & 0x007F_FFFF;

    if exp < -14 {
        let full_mant = 0x0080_0000 | mant;
        let shift = (-14 - exp) as u32 + 13;
        let round_bit = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut sub = (full_mant >> shift) as u16;
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | sub;
    }

    let h_exp = ((exp + 15) as u32) << 10;
    let round_bit = 0x1000u32;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant >= 0x0400 {
            let next_exp = exp + 16;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }

    sign | (h_exp as u16) | (h_mant as u16)
}

#[inline]
fn cell_idx(x: usize, y: usize, z: usize) -> usize {
    x + GI_GRID_DIM * (y + GI_GRID_DIM * z)
}

#[inline]
fn norm_f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn sample_cached_lod_voxel(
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

/// Build a world-snapped `64^3` coarse GI radiance + albedo/occupancy volume centered
/// around `center_world` with total extent `span_m` meters.
pub fn build_coarse_gi_volume(
    world: &mut AethStreamWorld,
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

    // Choose LOD level such that voxel_scale <= cell_size * 0.5 (e.g. span=256m -> cell=4m -> lod=1, 2m voxels).
    let max_lod = world.manifest().max_lod as i32;
    let lod = ((cell_size * 0.5).max(1.0).log2().floor() as i32).clamp(0, max_lod) as u8;
    let voxel_scale = (1u64 << lod) as f64;
    let samples_per_axis = ((cell_size / voxel_scale).round() as usize).clamp(1, 4);
    let sub_step = cell_size / samples_per_axis as f64;
    let total_sub = (samples_per_axis * samples_per_axis * samples_per_axis) as f32;

    // Pre-fetch all LOD bricks overlapping the snapped volume AABB so sampling requires no mutable world borrow.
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
                brick_cache.insert(bc, world.get_brick(LodCoord::new(lod, bc)));
            }
        }
    }

    let registry = world.registry();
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
                            let bid = sample_cached_lod_voxel(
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

                let idx = cell_idx(gx, gy, gz);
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
                    norm_f32_to_u8(albedo[0]),
                    norm_f32_to_u8(albedo[1]),
                    norm_f32_to_u8(albedo[2]),
                    norm_f32_to_u8(occ),
                ];
            }
        }
    }

    // Downward skylight column visibility: 1.0 in open sky, attenuating through ceilings/overhangs.
    let mut sky_vis = vec![0.0_f32; GI_GRID_CELLS];
    for gz in 0..GI_GRID_DIM {
        for gx in 0..GI_GRID_DIM {
            let mut vis = 1.0_f32;
            for gy in (0..GI_GRID_DIM).rev() {
                let idx = cell_idx(gx, gy, gz);
                let occ = occ_grid[idx];
                vis *= 1.0 - occ * 0.72;
                sky_vis[idx] = vis;
            }
        }
    }

    // Two lightweight lateral diffusion passes so plazas & overhangs get soft sky spill
    // while deep tunnels still remain attenuated.
    let mut sky_tmp = sky_vis.clone();
    for _ in 0..2 {
        for gz in 0..GI_GRID_DIM {
            for gy in 0..GI_GRID_DIM {
                for gx in 0..GI_GRID_DIM {
                    let idx = cell_idx(gx, gy, gz);
                    let occ = occ_grid[idx];
                    let mut nbr_sum = 0.0_f32;
                    let mut nbr_cnt = 0.0_f32;
                    if gx > 0 {
                        nbr_sum += sky_vis[cell_idx(gx - 1, gy, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gx + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[cell_idx(gx + 1, gy, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gy > 0 {
                        nbr_sum += sky_vis[cell_idx(gx, gy - 1, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gy + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[cell_idx(gx, gy + 1, gz)];
                        nbr_cnt += 1.0;
                    }
                    if gz > 0 {
                        nbr_sum += sky_vis[cell_idx(gx, gy, gz - 1)];
                        nbr_cnt += 1.0;
                    }
                    if gz + 1 < GI_GRID_DIM {
                        nbr_sum += sky_vis[cell_idx(gx, gy, gz + 1)];
                        nbr_cnt += 1.0;
                    }
                    let spilled = (nbr_sum / nbr_cnt) * 0.68 * (1.0 - occ * 0.85);
                    sky_tmp[idx] = sky_vis[idx].max(spilled);
                }
            }
        }
        std::mem::swap(&mut sky_vis, &mut sky_tmp);
    }

    // Combine emissive injection + sky bounce, then propagate 2 lateral bounce passes.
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
                    let idx = cell_idx(gx, gy, gz);
                    let occ = occ_grid[idx];
                    let atten = 0.55 * (1.0 - occ * 0.65);
                    let mut nbr = [0.0_f32; 3];
                    let mut cnt = 0.0_f32;
                    let mut add_nbr = |nx: usize, ny: usize, nz: usize| {
                        let n = rad_a[cell_idx(nx, ny, nz)];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::VoxelWorld;
    use aetheris_core::MaterialRegistry;

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = (h >> 10) & 0x1F;
        let mant = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut e = -14i32;
                let mut m = mant;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | (((exp as u32) + 112) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    #[test]
    fn f32_to_f16_handles_special_and_normal_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert!((f16_to_f32(f32_to_f16(5.5)) - 5.5).abs() < 1e-3);
        assert!((f16_to_f32(f32_to_f16(-2.25)) + 2.25).abs() < 1e-3);
    }

    #[test]
    fn coarse_gi_volume_has_64_cubed_cells_and_emissive_injection() {
        let mut world = VoxelWorld::new();
        // Place a warm lantern cluster at (16, 16, 16) and a stone ceiling above at y = 40..44
        world.fill_box([14, 14, 14], [17, 17, 17], BlockId::LANTERN_WARM);
        world.fill_box([0, 40, 0], [63, 43, 63], BlockId::STONE);
        world.compact_all();

        let mut stream =
            AethStreamWorld::from_voxel_world(world, MaterialRegistry::new(), "gi_test");
        let center = DVec3::new(32.0, 32.0, 32.0);
        let vol = build_coarse_gi_volume(&mut stream, center, 256.0);

        assert_eq!(vol.radiance_rgba16f.len(), 64 * 64 * 64);
        assert_eq!(vol.albedo_occ_rgba8.len(), 64 * 64 * 64);
        assert_eq!(vol.span_m, 256.0);

        // Origin must be snapped to 4m grid (256 / 64 = 4.0)
        assert_eq!(vol.origin_world.x.rem_euclid(4.0), 0.0);
        assert_eq!(vol.origin_world.y.rem_euclid(4.0), 0.0);
        assert_eq!(vol.origin_world.z.rem_euclid(4.0), 0.0);

        // Locate cell containing (16, 16, 16)
        let gx = ((16.0 - vol.origin_world.x) / 4.0).floor() as usize;
        let gy = ((16.0 - vol.origin_world.y) / 4.0).floor() as usize;
        let gz = ((16.0 - vol.origin_world.z) / 4.0).floor() as usize;
        let lantern_idx = cell_idx(gx, gy, gz);

        let rad_r = f16_to_f32(vol.radiance_rgba16f[lantern_idx][0]);
        let rad_g = f16_to_f32(vol.radiance_rgba16f[lantern_idx][1]);
        let rad_b = f16_to_f32(vol.radiance_rgba16f[lantern_idx][2]);
        // Warm lantern emits strongly in R > G > B
        assert!(rad_r > 2.0, "expected warm R radiance > 2.0, got {rad_r}");
        assert!(rad_r > rad_g && rad_g > rad_b);
        assert!(vol.albedo_occ_rgba8[lantern_idx][3] > 0);

        // Verify skylight attenuation beneath the stone ceiling vs open sky above
        let above_idx = cell_idx(gx, 60, gz);
        let below_idx = cell_idx(gx, gy, gz);
        let sky_above = f16_to_f32(vol.radiance_rgba16f[above_idx][3]);
        let sky_below = f16_to_f32(vol.radiance_rgba16f[below_idx][3]);
        assert!((sky_above - 1.0).abs() < 1e-3);
        assert!(sky_below < sky_above);
    }
}
