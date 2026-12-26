//! 3D DDA (Amanatides & Woo) voxel raycasting against `AethStreamWorld`.

use crate::lod::LodCoord;
use crate::stream::AethStreamWorld;
use aetheris_core::{BlockId, BrickCoord, split_block_coord};
use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Result of hitting a voxel along a ray in world block coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RaycastHit {
    /// Coordinates of the solid voxel that was hit.
    pub block: [i64; 3],
    /// Adjacent empty voxel coordinate on the hit face (`block + face_normal`).
    pub place: [i64; 3],
    /// Outward integer face normal pointing back toward the ray origin.
    pub face_normal: [i64; 3],
    /// Euclidean distance along the normalized ray from `origin` to the hit surface.
    pub distance: f64,
    /// Block identifier of the hit voxel.
    pub block_id: BlockId,
}

/// Cast a ray using Amanatides & Woo 3D DDA traversal across `LOD0` bricks.
///
/// Handles positive and negative coordinates identically via `floor()` and
/// skips `BlockId::WATER` unless `hit_water` is `true`.
pub fn raycast_voxel(
    world: &mut AethStreamWorld,
    origin: DVec3,
    dir: DVec3,
    max_dist: f64,
    hit_water: bool,
) -> Option<RaycastHit> {
    if max_dist <= 0.0 || !max_dist.is_finite() || !origin.is_finite() || !dir.is_finite() {
        return None;
    }

    let len_sq = dir.length_squared();
    if len_sq <= 1e-24 {
        return None;
    }
    let d = dir / len_sq.sqrt();

    let mut ix = origin.x.floor() as i64;
    let mut iy = origin.y.floor() as i64;
    let mut iz = origin.z.floor() as i64;

    let mut cached_bc: Option<BrickCoord> = None;
    let mut cached_brick = None;

    split_block_coord(ix, iy, iz)?;
    let mut sample_block = |x: i64, y: i64, z: i64| -> BlockId {
        let Some((bc, [lx, ly, lz])) = split_block_coord(x, y, z) else {
            return BlockId::AIR;
        };
        if cached_bc != Some(bc) {
            cached_bc = Some(bc);
            cached_brick = world.get_brick(LodCoord::new(0, bc));
        }
        cached_brick
            .as_ref()
            .map_or(BlockId::AIR, |b| b.get(lx, ly, lz))
    };

    let is_hit =
        |id: BlockId| -> bool { id != BlockId::AIR && (hit_water || id != BlockId::WATER) };

    // Handle rays originating inside a non-air voxel safely.
    let start_id = sample_block(ix, iy, iz);
    if is_hit(start_id) {
        return Some(RaycastHit {
            block: [ix, iy, iz],
            place: [ix, iy, iz],
            face_normal: [0, 0, 0],
            distance: 0.0,
            block_id: start_id,
        });
    }

    let (step_x, mut t_max_x, t_delta_x) = axis_dda(origin.x, ix, d.x);
    let (step_y, mut t_max_y, t_delta_y) = axis_dda(origin.y, iy, d.y);
    let (step_z, mut t_max_z, t_delta_z) = axis_dda(origin.z, iz, d.z);

    loop {
        let (t_hit, normal) = if t_max_x <= t_max_y && t_max_x <= t_max_z {
            let t = t_max_x;
            ix += step_x;
            t_max_x += t_delta_x;
            (t, [-step_x, 0, 0])
        } else if t_max_y <= t_max_z {
            let t = t_max_y;
            iy += step_y;
            t_max_y += t_delta_y;
            (t, [0, -step_y, 0])
        } else {
            let t = t_max_z;
            iz += step_z;
            t_max_z += t_delta_z;
            (t, [0, 0, -step_z])
        };

        if !t_hit.is_finite() || t_hit > max_dist {
            return None;
        }

        let id = sample_block(ix, iy, iz);
        if is_hit(id) {
            return Some(RaycastHit {
                block: [ix, iy, iz],
                place: [ix + normal[0], iy + normal[1], iz + normal[2]],
                face_normal: normal,
                distance: t_hit,
                block_id: id,
            });
        }
    }
}

#[inline]
fn axis_dda(origin: f64, voxel: i64, dir_component: f64) -> (i64, f64, f64) {
    if dir_component > 1e-15 {
        let boundary = (voxel + 1) as f64;
        (1, (boundary - origin) / dir_component, 1.0 / dir_component)
    } else if dir_component < -1e-15 {
        let boundary = voxel as f64;
        let neg_dir = -dir_component;
        (-1, (origin - boundary) / neg_dir, 1.0 / neg_dir)
    } else {
        (0, f64::INFINITY, f64::INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::VoxelWorld;
    use aetheris_core::MaterialRegistry;

    #[test]
    fn raycast_positive_and_negative_coords_and_water_passthrough() {
        let mut vw = VoxelWorld::new();
        vw.set_block(5, 2, 0, BlockId::CASTLE_BRICK);
        vw.set_block(3, 2, 0, BlockId::WATER);
        vw.set_block(-4, -3, -2, BlockId::GOLD_TRIM);
        vw.compact_all();

        let mut stream =
            AethStreamWorld::from_voxel_world(vw, MaterialRegistry::new(), "raycast_test");

        // Positive coords, skipping water
        let hit = raycast_voxel(
            &mut stream,
            DVec3::new(0.5, 2.5, 0.5),
            DVec3::X,
            32.0,
            false,
        )
        .expect("should hit castle brick through water");
        assert_eq!(hit.block, [5, 2, 0]);
        assert_eq!(hit.face_normal, [-1, 0, 0]);
        assert_eq!(hit.place, [4, 2, 0]);
        assert_eq!(hit.block_id, BlockId::CASTLE_BRICK);
        assert!((hit.distance - 4.5).abs() < 1e-9);

        // Positive coords, hitting water when hit_water == true
        let water_hit = raycast_voxel(&mut stream, DVec3::new(0.5, 2.5, 0.5), DVec3::X, 32.0, true)
            .expect("should hit water");
        assert_eq!(water_hit.block, [3, 2, 0]);
        assert_eq!(water_hit.block_id, BlockId::WATER);
        assert_eq!(water_hit.place, [2, 2, 0]);

        // Negative coords, shooting in -Y from above (-4, 1.5, -2)
        let neg_hit = raycast_voxel(
            &mut stream,
            DVec3::new(-3.5, 1.5, -1.5),
            DVec3::NEG_Y,
            16.0,
            false,
        )
        .expect("should hit negative gold block");
        assert_eq!(neg_hit.block, [-4, -3, -2]);
        assert_eq!(neg_hit.face_normal, [0, 1, 0]);
        assert_eq!(neg_hit.place, [-4, -2, -2]);
        assert_eq!(neg_hit.block_id, BlockId::GOLD_TRIM);
        assert!((neg_hit.distance - 3.5).abs() < 1e-9);

        // Zero direction or out of range returns None
        assert!(raycast_voxel(&mut stream, DVec3::ZERO, DVec3::ZERO, 10.0, false).is_none());
        assert!(
            raycast_voxel(&mut stream, DVec3::new(0.5, 2.5, 0.5), DVec3::X, 2.0, true).is_none()
        );
    }
}
