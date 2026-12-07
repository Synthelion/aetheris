//! Adaptive memory budgets, Linux `/proc/self/status` RSS reader, and telemetry snapshots.

use serde::{Deserialize, Serialize};
use std::fs;

/// Adaptive memory and GPU arena budgets scaled to host RAM and device VRAM.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryBudgets {
    pub ram_budget_mib: f64,
    pub vram_budget_mib: f64,
    pub brick_cache_budget_bytes: usize,
    pub rss_soft_limit_bytes: u64,
    pub vertex_arena_bytes: u64,
    pub index_arena_bytes: u64,
}

impl MemoryBudgets {
    /// Target frame time for 60 FPS (ms).
    pub const TARGET_FRAME_TIME_MS: f64 = 16.667;

    /// Compute budgets for the given host RAM and device VRAM sizes, honoring optional env overrides:
    /// `AETHERIS_RAM_BUDGET_MIB`, `AETHERIS_VRAM_BUDGET_MIB`, `AETHERIS_BRICK_CACHE_MIB`.
    pub fn for_hardware(system_ram_bytes: Option<u64>, device_vram_bytes: Option<u64>) -> Self {
        let mut ram_budget_mib = match system_ram_bytes {
            Some(bytes) if bytes > 0 => (bytes_to_mib(bytes) * 0.20).clamp(1024.0, 8192.0),
            _ => 2048.0,
        };
        if let Some(ov) = parse_env_f64("AETHERIS_RAM_BUDGET_MIB") {
            ram_budget_mib = ov.max(512.0);
        }

        let rss_soft_limit_bytes = ((ram_budget_mib * 0.85) * 1024.0 * 1024.0) as u64;

        let mut brick_cache_mib = (ram_budget_mib * 0.35).clamp(256.0, 2048.0);
        if let Some(ov) = parse_env_f64("AETHERIS_BRICK_CACHE_MIB") {
            brick_cache_mib = ov.max(128.0);
        }
        let brick_cache_budget_bytes = (brick_cache_mib * 1024.0 * 1024.0) as usize;

        let mut vram_budget_mib = match device_vram_bytes {
            Some(bytes) if bytes > 0 => (bytes_to_mib(bytes) * 0.72).clamp(1536.0, 16384.0),
            _ => 4096.0,
        };
        if let Some(ov) = parse_env_f64("AETHERIS_VRAM_BUDGET_MIB") {
            vram_budget_mib = ov.max(1024.0);
        }

        let vram_gib = match device_vram_bytes {
            Some(bytes) if bytes > 0 => bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            _ => 6.0,
        };
        let (vertex_mib, index_mib) = if vram_gib <= 4.5 {
            (320_u64, 128_u64)
        } else if vram_gib <= 10.0 {
            (640_u64, 256_u64)
        } else {
            (1024_u64, 384_u64)
        };

        Self {
            ram_budget_mib,
            vram_budget_mib,
            brick_cache_budget_bytes,
            rss_soft_limit_bytes,
            vertex_arena_bytes: vertex_mib * 1024 * 1024,
            index_arena_bytes: index_mib * 1024 * 1024,
        }
    }

    /// Detect host system RAM and build initial budgets (before Vulkan device selection).
    pub fn detect_host() -> Self {
        Self::for_hardware(detect_system_ram_bytes(), None)
    }
}

impl Default for MemoryBudgets {
    fn default() -> Self {
        Self::for_hardware(None, None)
    }
}

fn parse_env_f64(var: &str) -> Option<f64> {
    std::env::var(var)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

/// Detect total host physical RAM in bytes from `/proc/meminfo` on Linux.
pub fn detect_system_ram_bytes() -> Option<u64> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb_str = rest.trim().trim_end_matches("kB").trim();
            if let Ok(kb) = kb_str.parse::<u64>() {
                return Some(kb * 1024);
            }
        }
    }
    None
}

/// Read the current process Resident Set Size (VmRSS) in bytes from `/proc/self/status`.
pub fn read_process_rss_bytes() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb_str = rest.trim().trim_end_matches("kB").trim();
            if let Ok(kb) = kb_str.parse::<u64>() {
                return kb * 1024;
            }
        }
    }
    0
}

#[inline]
pub fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Real measured frame, memory, geometry, LOD, culling, and camera telemetry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub gpu_name: String,
    pub resolution: [u32; 2],
    pub frames_rendered: u64,
    pub fps: f64,
    pub frame_time_ms: f64,
    pub gpu_frame_ms: f64,
    pub rss_mib: f64,
    pub world_ram_mib: f64,
    pub brick_cache_ram_mib: f64,
    pub vram_allocated_mib: f64,
    pub vram_mega_buffer_mib: f64,
    pub vram_driver_usage_mib: f64,
    pub vram_driver_budget_mib: f64,
    pub bricks_loaded: usize,
    pub bricks_uniform: usize,
    pub bricks_paletted: usize,
    pub lod_nodes_resident: usize,
    pub gpu_meshes_total: u64,
    pub gpu_meshes_visible: u64,
    pub gpu_meshes_culled: u64,
    pub triangles: u64,
    pub draw_calls: u64,
    pub camera_pos: [f64; 3],
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn budgets_scale_across_hardware_tiers() {
        let low = MemoryBudgets::for_hardware(Some(4 * GIB), Some(4 * GIB));
        assert!((low.ram_budget_mib - 1024.0).abs() < 1e-6);
        assert_eq!(low.brick_cache_budget_bytes, (358.4 * MIB as f64) as usize);
        assert_eq!(low.vertex_arena_bytes, 320 * MIB);
        assert_eq!(low.index_arena_bytes, 128 * MIB);

        let mid = MemoryBudgets::for_hardware(Some(8 * GIB), Some(6 * GIB));
        assert!((mid.ram_budget_mib - 1638.4).abs() < 1e-3);
        assert_eq!(mid.vertex_arena_bytes, 640 * MIB);
        assert_eq!(mid.index_arena_bytes, 256 * MIB);

        let high = MemoryBudgets::for_hardware(Some(32 * GIB), Some(16 * GIB));
        assert!((high.ram_budget_mib - 6553.6).abs() < 1e-3);
        assert_eq!(high.brick_cache_budget_bytes, 2048 * MIB as usize);
        assert_eq!(high.vertex_arena_bytes, 1024 * MIB);
        assert_eq!(high.index_arena_bytes, 384 * MIB);
    }

    #[test]
    fn unknown_hardware_uses_safe_defaults() {
        let d = MemoryBudgets::default();
        assert!((d.ram_budget_mib - 2048.0).abs() < 1e-6);
        assert!((d.vram_budget_mib - 4096.0).abs() < 1e-6);
        assert_eq!(d.vertex_arena_bytes, 640 * MIB);
        assert_eq!(d.index_arena_bytes, 256 * MIB);
    }
}
