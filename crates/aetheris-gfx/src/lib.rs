//! Shader compilation, atmosphere and deferred GPU uniform structs,
//! LabPBR procedural textures, and Minecraft resource pack loader.

pub mod resource_pack;
pub mod shaders;
pub mod textures;

use bytemuck::{Pod, Zeroable};

/// Uniform buffer shared by atmosphere compute passes and sky pass (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct AtmosphereUbo {
    pub inv_view_proj: [[f32; 4]; 4],
    pub sun_dir_intensity: [f32; 4],
    pub cam_alt_km_aerial_max: [f32; 4],
}

/// Legacy frame uniform buffer (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FrameUbo {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub sun_dir_intensity: [f32; 4],
    pub cam_alt_km_aerial_max: [f32; 4],
    pub screen_params: [f32; 4],
}

/// Primary deferred frame uniform buffer (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RenderFrameUbo {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub unjittered_view_proj: [[f32; 4]; 4],
    pub prev_unjittered_view_proj: [[f32; 4]; 4],
    pub sun_dir_intensity: [f32; 4],
    /// `xyz = world pos for clouds/waves, w = cam_altitude_km`
    pub cam_world_pos_alt: [f32; 4],
    /// `xyz = cur_cam - prev_cam, w = z_near`
    pub camera_delta_near: [f32; 4],
    /// `width, height, time_sec, frame_index_f32`
    pub screen_time_jitter: [f32; 4],
    /// `jitter_ndc_x, jitter_ndc_y, prev_jitter_x, prev_jitter_y`
    pub jitter_and_aerial: [f32; 4],
    /// `shadow_pcf_taps, enable_gtao, enable_voxel_gi, water_ssr_steps`
    pub quality_flags: [u32; 4],
    /// `layer1_min_y, layer1_max_y, layer2_y, cloud_steps_f32`
    pub cloud_layer_params: [f32; 4],
    /// `gi_origin_rel_x, gi_origin_rel_y, gi_origin_rel_z, gi_span_m`
    pub fog_and_gi_origin: [f32; 4],
    /// `rgb = sky zone zenith color, w = zone_r_in`
    pub floor_sky_zenith: [f32; 4],
    /// `rgb = sky zone horizon color, w = zone_sun_elev_sin`
    pub floor_sky_horizon: [f32; 4],
    /// `x = blend (0..1), y = floor_y_world, z = sky_y_world, w = sun_intensity_scale`
    pub floor_sky_params: [f32; 4],
    /// `xy = (zone_center_xz - cam_pos_xz) as f32, z = cam_pos_y as f32, w = 0.0`
    pub floor_sky_center_rel: [f32; 4],
}

/// 4-cascade CSM uniform buffer (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CsmUbo {
    pub light_view_proj: [[[f32; 4]; 4]; 4],
    pub cascade_splits: [f32; 4],
    pub bias_params: [f32; 4],
    /// `xy = zone_center_rel_xz, z = sky_cutoff_y, w = r_clip`
    pub sky_zone_clip: [f32; 4],
    /// `x = active_sky_zone_blend, y = floor_y, z = cam_world_y, w = 0.0`
    pub sky_zone_flags: [f32; 4],
}

/// Post-processing uniform buffer for TAA, Bloom, Auto-Exposure, and AgX Tonemap (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PostUbo {
    pub screen_params: [f32; 4], // width, height, bloom_strength, manual_exposure
    pub flags: [u32; 4],         // enable_taa, enable_bloom, enable_auto_exposure, frame_index
}

/// Per-mesh-instance GPU data for indirect culling and vertex shading (`std430`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct MeshInstanceGpu {
    pub origin_scale: [f32; 4],
    pub aabb_min_rel: [f32; 4],
    pub aabb_max_rel: [f32; 4],
    pub draw_meta: [u32; 4],
}

/// Uniform buffer for GPU frustum and Reverse-Z Hi-Z occlusion culling (`std140`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CullUbo {
    pub frustum_planes: [[f32; 4]; 6],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_delta_near: [f32; 4],
    pub hiz_params: [u32; 4],
    pub counts: [u32; 4],
}

pub use resource_pack::load_resource_pack_overrides;
pub use textures::{MIP_LEVELS, PbrTextureArrays, ProceduralTextureArray, TEX_SIZE, TextureLayer};
