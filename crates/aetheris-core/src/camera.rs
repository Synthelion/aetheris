//! Double-precision camera with camera-relative view matrix and Reverse-Z projection.

use crate::coords::perspective_infinite_reverse_z;
use glam::{DVec3, Mat4, Vec3};

#[derive(Clone, Debug)]
pub struct Camera {
    pub pos: DVec3,
    /// Radians; `0.0` looks toward `-Z`, `+PI/2` looks toward `+X`.
    pub yaw: f32,
    /// Radians; clamped to `[-1.55, 1.55]`.
    pub pitch: f32,
    pub fov_y_deg: f32,
    pub near: f32,
    pub move_speed: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pos: DVec3::new(0.0, 28.0, 95.0),
            yaw: 0.0,
            pitch: -0.15,
            fov_y_deg: 60.0,
            near: 0.1,
            move_speed: 24.0,
        }
    }
}

impl Camera {
    #[inline]
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize()
    }

    #[inline]
    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }

    #[inline]
    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    /// Orient the camera from `eye` toward `target` in double-precision world space.
    pub fn look_at(&mut self, eye: DVec3, target: DVec3) {
        self.pos = eye;
        let dir = (target - eye).normalize_or_zero().as_vec3();
        if dir.length_squared() > 1e-8 {
            self.pitch = dir.y.clamp(-0.999, 0.999).asin();
            self.yaw = dir.x.atan2(-dir.z);
        }
    }

    /// Camera-relative view matrix (camera sits at local origin `(0, 0, 0)`).
    #[inline]
    pub fn view_matrix_camera_relative(&self) -> Mat4 {
        let fwd = self.forward();
        Mat4::look_to_rh(Vec3::ZERO, fwd, Vec3::Y)
    }

    /// Infinite Reverse-Z Vulkan projection matrix.
    #[inline]
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        perspective_infinite_reverse_z(self.fov_y_deg.to_radians(), aspect, self.near)
    }

    /// Adjust yaw and pitch from mouse delta in radians.
    #[inline]
    pub fn add_look_delta(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-1.55, 1.55);
    }

    /// Logarithmic speed scaling via mouse wheel steps.
    #[inline]
    pub fn adjust_speed(&mut self, wheel_steps: f32) {
        let factor = 1.25_f32.powf(wheel_steps);
        self.move_speed = (self.move_speed * factor).clamp(0.5, 2000.0);
    }
}
