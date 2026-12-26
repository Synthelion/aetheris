//! 64-bit world coordinates, brick indexing, camera-relative origin shifting,
//! and infinite Reverse-Z Vulkan projection math.

use glam::{DVec3, IVec3, Mat4, Vec3, Vec4};

/// Edge length of a cubic voxel brick in blocks.
pub const BRICK_SIZE: usize = 32;
/// Edge length as `i64`.
pub const BRICK_SIZE_I64: i64 = 32;
/// Edge length as `f64`.
pub const BRICK_SIZE_F64: f64 = 32.0;
/// Total voxels in a single `32^3` brick.
pub const BRICK_VOLUME: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE;

/// Brick coordinate in `32^3` brick grid space.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct BrickCoord(pub IVec3);

impl BrickCoord {
    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    pub fn checked_offset(self, dx: i32, dy: i32, dz: i32) -> Option<Self> {
        Some(Self::new(
            self.0.x.checked_add(dx)?,
            self.0.y.checked_add(dy)?,
            self.0.z.checked_add(dz)?,
        ))
    }

    /// World-space origin `(x, y, z)` of this brick in double precision.
    #[inline]
    pub fn world_origin(self) -> DVec3 {
        DVec3::new(
            self.0.x as f64 * BRICK_SIZE_F64,
            self.0.y as f64 * BRICK_SIZE_F64,
            self.0.z as f64 * BRICK_SIZE_F64,
        )
    }

    /// Integer block-space minimum corner of this brick.
    #[inline]
    pub fn block_origin(self) -> [i64; 3] {
        [
            self.0.x as i64 * BRICK_SIZE_I64,
            self.0.y as i64 * BRICK_SIZE_I64,
            self.0.z as i64 * BRICK_SIZE_I64,
        ]
    }
}

/// 64-bit continuous world position (`f64` meters/blocks, right-handed Y-up).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldPos(pub DVec3);

impl WorldPos {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self(DVec3::new(x, y, z))
    }
}

/// Split an integer `i64` block coordinate into `(BrickCoord, local_xyz in 0..32)`.
#[inline]
pub fn split_block_coord(x: i64, y: i64, z: i64) -> Option<(BrickCoord, [usize; 3])> {
    let bx = i32::try_from(x.div_euclid(BRICK_SIZE_I64)).ok()?;
    let by = i32::try_from(y.div_euclid(BRICK_SIZE_I64)).ok()?;
    let bz = i32::try_from(z.div_euclid(BRICK_SIZE_I64)).ok()?;
    let lx = x.rem_euclid(BRICK_SIZE_I64) as usize;
    let ly = y.rem_euclid(BRICK_SIZE_I64) as usize;
    let lz = z.rem_euclid(BRICK_SIZE_I64) as usize;
    Some((BrickCoord::new(bx, by, bz), [lx, ly, lz]))
}

/// Convert a double-precision world origin to camera-relative `f32` coordinates
/// so vertices near the camera never suffer `f32` precision jitter even at 10+ km.
#[inline]
pub fn camera_relative_f32(brick_origin: DVec3, camera_pos: DVec3) -> Vec3 {
    (brick_origin - camera_pos).as_vec3()
}

/// Right-handed Y-up to Vulkan NDC infinite Reverse-Z perspective matrix.
///
/// - Vulkan NDC: `x in [-1, 1]` right, `y in [-1, 1]` **down**, `z in [0, 1]`.
/// - Reverse-Z: `z = z_near` maps to `z_ndc = 1.0`; `z -> +inf` maps to `z_ndc = 0.0`.
/// - Requires `D32_SFLOAT` cleared to `0.0` and `VK_COMPARE_OP_GREATER_OR_EQUAL`.
pub fn perspective_infinite_reverse_z(fov_y_rad: f32, aspect: f32, z_near: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    Mat4::from_cols(
        Vec4::new(f / aspect.max(1e-4), 0.0, 0.0, 0.0),
        Vec4::new(0.0, -f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, -1.0),
        Vec4::new(0.0, 0.0, z_near, 0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_negative_coords_correctly() {
        let (b, l) = split_block_coord(-1, -33, 32).unwrap();
        assert_eq!(b, BrickCoord::new(-1, -2, 1));
        assert_eq!(l, [31, 31, 0]);
    }

    #[test]
    fn camera_relative_preserves_submillimeter_at_10km() {
        let cam = DVec3::new(10_000.125, -1500.5, -8_500.75);
        let obj = DVec3::new(10_002.125, -1500.5, -8_500.75);
        let rel = camera_relative_f32(obj, cam);
        assert!((rel.x - 2.0).abs() < 1e-6);
        assert!(rel.y.abs() < 1e-6);
        assert!(rel.z.abs() < 1e-6);
    }

    #[test]
    fn reverse_z_maps_near_to_one_and_far_to_zero() {
        let proj = perspective_infinite_reverse_z(60.0_f32.to_radians(), 16.0 / 9.0, 0.1);
        let p_near = proj * Vec4::new(0.0, 0.0, -0.1, 1.0);
        assert!((p_near.z / p_near.w - 1.0).abs() < 1e-5);

        let p_far = proj * Vec4::new(0.0, 0.0, -10_000.0, 1.0);
        let z_far = p_far.z / p_far.w;
        assert!(z_far > 0.0 && z_far < 2e-5);

        // Vulkan Y-down: positive view-space Y (+up) must map to negative NDC Y.
        let p_up = proj * Vec4::new(0.0, 1.0, -5.0, 1.0);
        assert!(p_up.y / p_up.w < 0.0);
    }
}
