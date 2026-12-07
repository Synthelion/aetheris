//! Compiled SPIR-V shader byte slices generated at build time by `glslc`.

pub const SKY_TRANSMITTANCE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_transmittance.comp.spv"));
pub const SKY_MULTISCATTER_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_multiscatter.comp.spv"));
pub const SKY_VIEW_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_view.comp.spv"));
pub const SKY_AERIAL_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_aerial.comp.spv"));
pub const SKY_PASS_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_pass.vert.spv"));
pub const SKY_PASS_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sky_pass.frag.spv"));
pub const VOXEL_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxel.vert.spv"));
pub const VOXEL_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxel.frag.spv"));
pub const TONEMAP_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.vert.spv"));
pub const TONEMAP_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.frag.spv"));
pub const EGUI_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/egui.vert.spv"));
pub const EGUI_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/egui.frag.spv"));
pub const HIZ_DOWNSAMPLE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/hiz_downsample.comp.spv"));
pub const CULL_INDIRECT_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/cull_indirect.comp.spv"));
pub const SHADOW_CSM_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shadow_csm.vert.spv"));
pub const GBUFFER_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gbuffer.vert.spv"));
pub const GBUFFER_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gbuffer.frag.spv"));
pub const GTAO_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gtao.comp.spv"));
pub const VOXEL_GI_PROPAGATE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/voxel_gi_propagate.comp.spv"));
pub const DEFERRED_LIT_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/deferred_lit.comp.spv"));
pub const VOLUMETRIC_CLOUDS_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/volumetric_clouds.comp.spv"));
pub const FROXEL_FOG_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/froxel_fog.comp.spv"));
pub const WATER_VERT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/water.vert.spv"));
pub const WATER_FRAG: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/water.frag.spv"));
pub const TAA_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/taa.comp.spv"));
pub const BLOOM_DOWNSAMPLE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bloom_downsample.comp.spv"));
pub const BLOOM_UPSAMPLE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bloom_upsample.comp.spv"));
pub const AUTO_EXPOSURE_COMP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/auto_exposure.comp.spv"));

/// Convert raw SPIR-V bytes into a `u32` word vector suitable for `vkCreateShaderModule`.
pub fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "SPIR-V byte length must be a multiple of 4");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
