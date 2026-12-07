//! Player control modes and Explorer AABB voxel physics with auto step-up.

use aetheris_core::{BlockId, Camera};
use aetheris_world::AethStreamWorld;
use glam::DVec3;

const WALK_SPEED: f64 = 5.6;
const SPRINT_SPEED: f64 = 9.5;
const GRAVITY: f64 = -24.0;
const TERMINAL_VEL_Y: f64 = -48.0;
const JUMP_IMPULSE: f64 = 8.6;
const STEP_UP_HEIGHT: f64 = 0.6;
const COLLISION_EPS: f64 = 1e-6;
const MAX_SUBSTEP_DIST: f64 = 0.2;

/// Active camera/interaction control mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ControlMode {
    Freecam,
    Explorer,
    Builder,
}

impl ControlMode {
    #[inline]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Freecam => "Freecam",
            Self::Explorer => "Explorer",
            Self::Builder => "Builder",
        }
    }
}

/// Kinematic AABB physics state for Explorer mode.
#[derive(Clone, Debug)]
pub struct PlayerPhysics {
    pub vel: DVec3,
    pub on_ground: bool,
    pub eye_height: f64,
    pub half_width: f64,
    pub height: f64,
}

impl Default for PlayerPhysics {
    fn default() -> Self {
        Self {
            vel: DVec3::ZERO,
            on_ground: false,
            eye_height: 1.62,
            half_width: 0.30,
            height: 1.80,
        }
    }
}

/// Returns `true` when voxel `(x, y, z)` blocks player AABB movement.
#[inline]
pub fn is_solid(world: &mut AethStreamWorld, x: i64, y: i64, z: i64) -> bool {
    let id = world.get_block(x, y, z);
    id != BlockId::AIR && id != BlockId::WATER
}

/// Checks all integer voxels overlapping the player's axis-aligned bounding box.
pub fn aabb_collides(world: &mut AethStreamWorld, feet: DVec3, half_w: f64, height: f64) -> bool {
    if half_w <= 0.0 || height <= 0.0 {
        return false;
    }
    let min_x = (feet.x - half_w + COLLISION_EPS).floor() as i64;
    let max_x = (feet.x + half_w - COLLISION_EPS).floor() as i64;
    let min_y = (feet.y + COLLISION_EPS).floor() as i64;
    let max_y = (feet.y + height - COLLISION_EPS).floor() as i64;
    let min_z = (feet.z - half_w + COLLISION_EPS).floor() as i64;
    let max_z = (feet.z + half_w - COLLISION_EPS).floor() as i64;

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                if is_solid(world, x, y, z) {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Axis {
    X,
    Y,
    Z,
}

impl PlayerPhysics {
    /// Advance Explorer gravity, jump, planar locomotion, and axis-separated collision with step-up.
    #[allow(clippy::too_many_arguments)]
    pub fn step_explorer(
        &mut self,
        world: &mut AethStreamWorld,
        camera: &mut Camera,
        move_fwd: f64,
        move_right: f64,
        jump: bool,
        sprint: bool,
        dt: f64,
    ) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let dt = dt.min(0.25);

        let (sy, cy) = camera.yaw.sin_cos();
        let fwd_xz = DVec3::new(sy as f64, 0.0, -(cy as f64));
        let right_xz = DVec3::new(cy as f64, 0.0, sy as f64);

        let mut wish = fwd_xz * move_fwd + right_xz * move_right;
        let wish_len_sq = wish.length_squared();
        if wish_len_sq > 1.0 {
            wish /= wish_len_sq.sqrt();
        }
        let speed = if sprint { SPRINT_SPEED } else { WALK_SPEED };
        self.vel.x = wish.x * speed;
        self.vel.z = wish.z * speed;

        if self.on_ground && jump {
            self.vel.y = JUMP_IMPULSE;
            self.on_ground = false;
        }

        let mut feet = camera.pos - DVec3::new(0.0, self.eye_height, 0.0);

        // Substep large displacements so fast movement or terminal fall never tunnels thin walls/floors.
        let est_max_vy = (self.vel.y + GRAVITY * dt).abs().max(self.vel.y.abs());
        let max_disp = (self.vel.x.abs().max(self.vel.z.abs()).max(est_max_vy)) * dt;
        let sub_steps = ((max_disp / MAX_SUBSTEP_DIST).ceil() as usize).clamp(1, 64);
        let sub_dt = dt / sub_steps as f64;

        for _ in 0..sub_steps {
            self.vel.y = (self.vel.y + GRAVITY * sub_dt).max(TERMINAL_VEL_Y);

            // 1. Resolve Y axis first.
            let dy = self.vel.y * sub_dt;
            let (next_y, hit_y) = self.resolve_axis(world, feet, Axis::Y, dy);
            feet.y = next_y;
            if hit_y {
                if dy < 0.0 {
                    self.on_ground = true;
                }
                self.vel.y = 0.0;
            } else if dy.abs() > 0.0 {
                self.on_ground = false;
            }

            // 2. Resolve X axis (with 0.6 m auto step-up when grounded).
            let dx = self.vel.x * sub_dt;
            if dx != 0.0 {
                let (next_x, hit_x) = self.resolve_axis(world, feet, Axis::X, dx);
                if !hit_x {
                    feet.x = next_x;
                } else if !self.try_step_up(world, &mut feet, Axis::X, dx) {
                    feet.x = next_x;
                    self.vel.x = 0.0;
                }
            }

            // 3. Resolve Z axis (with 0.6 m auto step-up when grounded).
            let dz = self.vel.z * sub_dt;
            if dz != 0.0 {
                let (next_z, hit_z) = self.resolve_axis(world, feet, Axis::Z, dz);
                if !hit_z {
                    feet.z = next_z;
                } else if !self.try_step_up(world, &mut feet, Axis::Z, dz) {
                    feet.z = next_z;
                    self.vel.z = 0.0;
                }
            }
        }

        camera.pos = feet + DVec3::new(0.0, self.eye_height, 0.0);
    }

    fn try_step_up(
        &mut self,
        world: &mut AethStreamWorld,
        feet: &mut DVec3,
        axis: Axis,
        delta: f64,
    ) -> bool {
        if !self.on_ground {
            return false;
        }
        let raised_here = DVec3::new(feet.x, feet.y + STEP_UP_HEIGHT, feet.z);
        if aabb_collides(world, raised_here, self.half_width, self.height) {
            return false;
        }
        let mut stepped = raised_here;
        match axis {
            Axis::X => stepped.x += delta,
            Axis::Z => stepped.z += delta,
            Axis::Y => return false,
        }
        if aabb_collides(world, stepped, self.half_width, self.height) {
            return false;
        }

        // Settle down onto the top surface of the stepped obstacle if it sits below STEP_UP_HEIGHT.
        let (settled_y, landed) = self.resolve_axis(world, stepped, Axis::Y, -STEP_UP_HEIGHT);
        if landed && settled_y >= feet.y {
            stepped.y = settled_y;
            self.on_ground = true;
        }
        *feet = stepped;
        true
    }

    fn resolve_axis(
        &self,
        world: &mut AethStreamWorld,
        feet: DVec3,
        axis: Axis,
        delta: f64,
    ) -> (f64, bool) {
        let orig = match axis {
            Axis::X => feet.x,
            Axis::Y => feet.y,
            Axis::Z => feet.z,
        };
        if delta == 0.0 {
            return (orig, false);
        }

        let mut candidate = feet;
        match axis {
            Axis::X => candidate.x += delta,
            Axis::Y => candidate.y += delta,
            Axis::Z => candidate.z += delta,
        }

        if !aabb_collides(world, candidate, self.half_width, self.height) {
            let val = match axis {
                Axis::X => candidate.x,
                Axis::Y => candidate.y,
                Axis::Z => candidate.z,
            };
            return (val, false);
        }

        // If starting state is already non-colliding, snap cleanly to the hit voxel boundary.
        if !aabb_collides(world, feet, self.half_width, self.height) {
            if let Some(snapped) = self.snap_to_voxel_face(world, feet, candidate, axis, delta) {
                return (snapped, true);
            }

            // Binary-search fallback for corner cases so we still advance smoothly right up to contact.
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            for _ in 0..18 {
                let mid = 0.5 * (lo + hi);
                let mut probe = feet;
                match axis {
                    Axis::X => probe.x += delta * mid,
                    Axis::Y => probe.y += delta * mid,
                    Axis::Z => probe.z += delta * mid,
                }
                if aabb_collides(world, probe, self.half_width, self.height) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return (orig + delta * lo, true);
        }

        (orig, true)
    }

    fn snap_to_voxel_face(
        &self,
        world: &mut AethStreamWorld,
        feet: DVec3,
        candidate: DVec3,
        axis: Axis,
        delta: f64,
    ) -> Option<f64> {
        let min_x = (candidate.x - self.half_width + COLLISION_EPS).floor() as i64;
        let max_x = (candidate.x + self.half_width - COLLISION_EPS).floor() as i64;
        let min_y = (candidate.y + COLLISION_EPS).floor() as i64;
        let max_y = (candidate.y + self.height - COLLISION_EPS).floor() as i64;
        let min_z = (candidate.z - self.half_width + COLLISION_EPS).floor() as i64;
        let max_z = (candidate.z + self.half_width - COLLISION_EPS).floor() as i64;

        let mut hit_coord: Option<i64> = None;
        for y in min_y..=max_y {
            for z in min_z..=max_z {
                for x in min_x..=max_x {
                    if !is_solid(world, x, y, z) {
                        continue;
                    }
                    let c = match axis {
                        Axis::X => x,
                        Axis::Y => y,
                        Axis::Z => z,
                    };
                    hit_coord = Some(match hit_coord {
                        Some(prev) if delta > 0.0 => prev.min(c),
                        Some(prev) => prev.max(c),
                        None => c,
                    });
                }
            }
        }

        let voxel = hit_coord?;
        let snapped = match axis {
            Axis::X => {
                if delta > 0.0 {
                    voxel as f64 - self.half_width
                } else {
                    (voxel + 1) as f64 + self.half_width
                }
            }
            Axis::Y => {
                if delta > 0.0 {
                    voxel as f64 - self.height
                } else {
                    (voxel + 1) as f64
                }
            }
            Axis::Z => {
                if delta > 0.0 {
                    voxel as f64 - self.half_width
                } else {
                    (voxel + 1) as f64 + self.half_width
                }
            }
        };

        let mut test = feet;
        match axis {
            Axis::X => test.x = snapped,
            Axis::Y => test.y = snapped,
            Axis::Z => test.z = snapped,
        }
        if !aabb_collides(world, test, self.half_width, self.height) {
            Some(snapped)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aetheris_core::MaterialRegistry;
    use aetheris_world::VoxelWorld;
    use std::f32::consts::FRAC_PI_2;

    fn make_flat_floor_world() -> AethStreamWorld {
        let mut vw = VoxelWorld::new();
        for x in -12..=12 {
            for z in -12..=12 {
                vw.set_block(x, 0, z, BlockId::STONE);
            }
        }
        vw.compact_all();
        AethStreamWorld::from_voxel_world(vw, MaterialRegistry::new(), "player_test")
    }

    #[test]
    fn gravity_lands_player_cleanly_on_floor_without_falling_through() {
        let mut world = make_flat_floor_world();
        let mut physics = PlayerPhysics::default();
        let mut camera = Camera {
            pos: DVec3::new(0.5, 6.0 + physics.eye_height, 0.5),
            ..Default::default()
        };

        for _ in 0..180 {
            physics.step_explorer(&mut world, &mut camera, 0.0, 0.0, false, false, 1.0 / 60.0);
        }

        let feet_y = camera.pos.y - physics.eye_height;
        assert!(physics.on_ground, "player should be grounded on y=0 floor");
        assert!(
            (feet_y - 1.0).abs() < 1e-6,
            "expected feet.y == 1.0, got {feet_y}"
        );
        assert_eq!(physics.vel.y, 0.0);
    }

    #[test]
    fn horizontal_wall_collision_stops_player_without_tunneling() {
        let mut vw = VoxelWorld::new();
        for x in -12..=12 {
            for z in -12..=12 {
                vw.set_block(x, 0, z, BlockId::STONE);
            }
        }
        // Solid 1-block-thick wall at x = 5 spanning y = 1..=4, z = -6..=6.
        for y in 1..=4 {
            for z in -6..=6 {
                vw.set_block(5, y, z, BlockId::CASTLE_BRICK);
            }
        }
        vw.compact_all();
        let mut world =
            AethStreamWorld::from_voxel_world(vw, MaterialRegistry::new(), "wall_test");

        let mut physics = PlayerPhysics::default();
        let mut camera = Camera {
            pos: DVec3::new(1.5, 1.0 + physics.eye_height, 0.5),
            yaw: FRAC_PI_2, // faces +X
            pitch: 0.0,
            ..Default::default()
        };

        for _ in 0..120 {
            physics.step_explorer(&mut world, &mut camera, 1.0, 0.0, false, true, 1.0 / 60.0);
        }

        let max_allowed_x = 5.0 - physics.half_width;
        assert!(
            camera.pos.x <= max_allowed_x + 1e-6,
            "player tunneled past wall: x={} > {max_allowed_x}",
            camera.pos.x
        );
        assert!(
            (camera.pos.x - max_allowed_x).abs() < 1e-5,
            "player should rest cleanly against x=5 wall face ({max_allowed_x}), got {}",
            camera.pos.x
        );
    }
}
