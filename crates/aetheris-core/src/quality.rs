//! Graphics quality presets (Low, Medium, High, Ultra).

use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum QualityPreset {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl FromStr for QualityPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "ultra" => Ok(Self::Ultra),
            other => Err(format!(
                "Unknown quality preset '{other}' (expected low|medium|high|ultra)"
            )),
        }
    }
}

impl QualityPreset {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    pub fn config(self) -> QualityConfig {
        match self {
            Self::Low => QualityConfig {
                preset: self,
                csm_resolution: 1024,
                shadow_pcf_taps: 4,
                enable_gtao: false,
                enable_voxel_gi: false,
                cloud_steps: 0,
                enable_froxel_fog: false,
                water_ssr_steps: 0,
                enable_taa: false,
                enable_bloom: false,
                enable_auto_exposure: true,
            },
            Self::Medium => QualityConfig {
                preset: self,
                csm_resolution: 1536,
                shadow_pcf_taps: 8,
                enable_gtao: true,
                enable_voxel_gi: true,
                cloud_steps: 24,
                enable_froxel_fog: true,
                water_ssr_steps: 16,
                enable_taa: true,
                enable_bloom: true,
                enable_auto_exposure: true,
            },
            Self::High => QualityConfig {
                preset: self,
                csm_resolution: 2048,
                shadow_pcf_taps: 16,
                enable_gtao: true,
                enable_voxel_gi: true,
                cloud_steps: 36,
                enable_froxel_fog: true,
                water_ssr_steps: 32,
                enable_taa: true,
                enable_bloom: true,
                enable_auto_exposure: true,
            },
            Self::Ultra => QualityConfig {
                preset: self,
                csm_resolution: 2048,
                shadow_pcf_taps: 24,
                enable_gtao: true,
                enable_voxel_gi: true,
                cloud_steps: 52,
                enable_froxel_fog: true,
                water_ssr_steps: 48,
                enable_taa: true,
                enable_bloom: true,
                enable_auto_exposure: true,
            },
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityConfig {
    pub preset: QualityPreset,
    pub csm_resolution: u32,
    pub shadow_pcf_taps: u32,
    pub enable_gtao: bool,
    pub enable_voxel_gi: bool,
    pub cloud_steps: u32,
    pub enable_froxel_fog: bool,
    pub water_ssr_steps: u32,
    pub enable_taa: bool,
    pub enable_bloom: bool,
    pub enable_auto_exposure: bool,
}
