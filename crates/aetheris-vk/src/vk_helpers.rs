//! Vulkan pipeline builders, barrier helpers, CSM cascade math, and Halton jitter.

use crate::context::{GpuImage, VkContext};
use crate::egui_vk::transition_image;
use crate::mesher::VoxelVertex;
use aetheris_gfx::PbrTextureArrays;
use aetheris_gfx::shaders::bytes_to_words;
use ash::vk;
use glam::{DVec3, Mat4, Vec3, Vec4};
use gpu_allocator::MemoryLocation;

#[inline]
pub fn halton(index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let mut i = index;
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Compute one texel-snapped camera-relative orthographic light-view-proj matrix
/// for a single CSM cascade radius.
pub fn compute_csm_cascade_matrix(
    camera_pos: DVec3,
    sun_dir: Vec3,
    csm_res: u32,
    radius: f32,
) -> Mat4 {
    let ldir = sun_dir.normalize_or_zero();
    let up = if ldir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
    let light_view_origin = Mat4::look_to_rh(Vec3::ZERO, -ldir, up);
    let texel_size = (2.0 * radius as f64) / (csm_res.max(1) as f64);
    // Snap camera position in light space to texel grid to prevent shadow swimming
    let cam_ls = light_view_origin.transform_point3(camera_pos.as_vec3());
    let snapped_x = (cam_ls.x as f64 / texel_size).floor() * texel_size;
    let snapped_y = (cam_ls.y as f64 / texel_size).floor() * texel_size;
    let offset_x = (cam_ls.x as f64 - snapped_x) as f32;
    let offset_y = (cam_ls.y as f64 - snapped_y) as f32;

    let depth_span = (radius * 2.5).max(2400.0);
    let light_view = Mat4::look_to_rh(ldir * depth_span, -ldir, up);
    let mut proj = Mat4::orthographic_rh(
        -radius + offset_x,
        radius + offset_x,
        -radius + offset_y,
        radius + offset_y,
        1.0,
        depth_span * 2.0,
    );
    proj.y_axis.y *= -1.0; // Vulkan NDC Y-down
    proj * light_view
}

/// Compute 4 texel-snapped camera-relative orthographic light-view-proj matrices
/// covering `[48.0, 220.0, 1100.0, 4500.0]` m around the camera.
pub fn compute_csm_matrices(
    camera_pos: DVec3,
    sun_dir: Vec3,
    csm_res: u32,
    radii: [f32; 4],
) -> [[[f32; 4]; 4]; 4] {
    let mut out = [Mat4::IDENTITY.to_cols_array_2d(); 4];
    for (i, &r) in radii.iter().enumerate() {
        out[i] = compute_csm_cascade_matrix(camera_pos, sun_dir, csm_res, r).to_cols_array_2d();
    }
    out
}

/// Conservative clip-space AABB visibility check against an orthographic Vulkan CSM matrix
/// (`x, y in [-1, 1]`, `z in [0, 1]`).
#[inline]
pub fn csm_aabb_intersects_clip(light_vp: Mat4, center: Vec3, half_extent: Vec3) -> bool {
    let clip_center = (light_vp * Vec4::new(center.x, center.y, center.z, 1.0)).truncate();
    let ax = light_vp.x_axis.truncate().abs();
    let ay = light_vp.y_axis.truncate().abs();
    let az = light_vp.z_axis.truncate().abs();
    let clip_extent = ax * half_extent.x + ay * half_extent.y + az * half_extent.z;
    !(clip_center.x + clip_extent.x < -1.0
        || clip_center.x - clip_extent.x > 1.0
        || clip_center.y + clip_extent.y < -1.0
        || clip_center.y - clip_extent.y > 1.0
        || clip_center.z + clip_extent.z < 0.0
        || clip_center.z - clip_extent.z > 1.0)
}

pub fn dsl_binding(
    binding: u32,
    ty: vk::DescriptorType,
    stages: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding {
        binding,
        descriptor_type: ty,
        descriptor_count: 1,
        stage_flags: stages,
        ..Default::default()
    }
}

pub fn create_dsl(
    ctx: &VkContext,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, String> {
    unsafe {
        ctx.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            None,
        )
    }
    .map_err(|e| format!("create_descriptor_set_layout failed: {e}"))
}

pub fn create_shader_mod(ctx: &VkContext, spv: &[u8]) -> Result<vk::ShaderModule, String> {
    let words = bytes_to_words(spv);
    unsafe {
        ctx.device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| format!("create_shader_module failed: {e}"))
}

pub fn create_compute_pipeline(
    ctx: &VkContext,
    dsl: vk::DescriptorSetLayout,
    spv: &[u8],
    push_size: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let set_layouts = [dsl];
    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_size,
    }];
    let pl_info = if push_size > 0 {
        vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges)
    } else {
        vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts)
    };
    let pl = unsafe { ctx.device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("compute pl failed: {e}"))?;
    let mod_ = create_shader_mod(ctx, spv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(mod_)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pl);
    let pipe = unsafe {
        ctx.device
            .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
    }
    .map_err(|e| format!("create_compute_pipelines failed: {:?}", e.1))?[0];
    unsafe {
        ctx.device.destroy_shader_module(mod_, None);
    }
    Ok((pl, pipe))
}

pub fn voxel_vertex_input() -> (
    [vk::VertexInputBindingDescription; 1],
    [vk::VertexInputAttributeDescription; 4],
) {
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<VoxelVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32_UINT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32_UINT,
            offset: 4,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32_UINT,
            offset: 8,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::R32_UINT,
            offset: 12,
        },
    ];
    (bindings, attrs)
}

pub fn create_shadow_csm_pipeline(
    ctx: &VkContext,
    dsl: vk::DescriptorSetLayout,
    vert_spv: &[u8],
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let set_layouts = [dsl];
    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX,
        offset: 0,
        size: 4,
    }];
    let pl = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges),
            None,
        )
    }
    .map_err(|e| format!("shadow csm pl failed: {e}"))?;
    let vmod = create_shader_mod(ctx, vert_spv)?;
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vmod)
        .name(c"main")];
    let (bindings, attrs) = voxel_vertex_input();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.5)
        .depth_bias_slope_factor(1.75)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let cb = vk::PipelineColorBlendStateCreateInfo::default();
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut ri = vk::PipelineRenderingCreateInfo::default()
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .push_next(&mut ri);
    let pipe = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp], None)
    }
    .map_err(|e| format!("shadow csm pipeline failed: {:?}", e.1))?[0];
    unsafe {
        ctx.device.destroy_shader_module(vmod, None);
    }
    Ok((pl, pipe))
}

pub fn create_gbuffer_pipeline(
    ctx: &VkContext,
    dsl: vk::DescriptorSetLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let set_layouts = [dsl];
    let pl = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )
    }
    .map_err(|e| format!("gbuffer pl failed: {e}"))?;
    let vmod = create_shader_mod(ctx, vert_spv)?;
    let fmod = create_shader_mod(ctx, frag_spv)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vmod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fmod)
            .name(c"main"),
    ];
    let (bindings, attrs) = voxel_vertex_input();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let cba = [
        vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        4
    ];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let formats = [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R16G16_SFLOAT,
    ];
    let mut ri = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .push_next(&mut ri);
    let pipe = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp], None)
    }
    .map_err(|e| format!("gbuffer pipeline failed: {:?}", e.1))?[0];
    unsafe {
        ctx.device.destroy_shader_module(vmod, None);
        ctx.device.destroy_shader_module(fmod, None);
    }
    Ok((pl, pipe))
}

pub fn create_water_pipeline(
    ctx: &VkContext,
    dsl: vk::DescriptorSetLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let set_layouts = [dsl];
    let pl = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )
    }
    .map_err(|e| format!("water pl failed: {e}"))?;
    let vmod = create_shader_mod(ctx, vert_spv)?;
    let fmod = create_shader_mod(ctx, frag_spv)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vmod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fmod)
            .name(c"main"),
    ];
    let (bindings, attrs) = voxel_vertex_input();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let cba = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut ri = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .push_next(&mut ri);
    let pipe = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp], None)
    }
    .map_err(|e| format!("water pipeline failed: {:?}", e.1))?[0];
    unsafe {
        ctx.device.destroy_shader_module(vmod, None);
        ctx.device.destroy_shader_module(fmod, None);
    }
    Ok((pl, pipe))
}

pub fn create_tonemap_pipeline(
    ctx: &VkContext,
    dsl: vk::DescriptorSetLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    ldr_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let set_layouts = [dsl];
    let pl = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )
    }
    .map_err(|e| format!("tonemap pl failed: {e}"))?;
    let vmod = create_shader_mod(ctx, vert_spv)?;
    let fmod = create_shader_mod(ctx, frag_spv)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vmod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fmod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let cba = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let formats = [ldr_format];
    let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

    let gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .push_next(&mut ri);
    let pipe = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp], None)
    }
    .map_err(|e| format!("tonemap pipeline failed: {:?}", e.1))?[0];
    unsafe {
        ctx.device.destroy_shader_module(vmod, None);
        ctx.device.destroy_shader_module(fmod, None);
    }
    Ok((pl, pipe))
}

pub fn upload_pbr_texture_arrays(
    ctx: &VkContext,
    pbr: &PbrTextureArrays,
    tex_size: u32,
    mip_levels: u32,
) -> Result<(GpuImage, GpuImage, GpuImage), String> {
    let albedo = upload_single_layer_array(
        ctx,
        "pbr_albedo_array",
        &pbr.albedo_layers,
        vk::Format::R8G8B8A8_SRGB,
        tex_size,
        mip_levels,
    )?;
    let normal = upload_single_layer_array(
        ctx,
        "pbr_normal_array",
        &pbr.normal_layers,
        vk::Format::R8G8B8A8_UNORM,
        tex_size,
        mip_levels,
    )?;
    let spec = upload_single_layer_array(
        ctx,
        "pbr_spec_array",
        &pbr.specular_layers,
        vk::Format::R8G8B8A8_UNORM,
        tex_size,
        mip_levels,
    )?;
    Ok((albedo, normal, spec))
}

fn upload_single_layer_array(
    ctx: &VkContext,
    name: &str,
    layers_data: &[aetheris_gfx::TextureLayer],
    format: vk::Format,
    tex_size: u32,
    mip_levels: u32,
) -> Result<GpuImage, String> {
    let layers = layers_data.len() as u32;
    let img = ctx.create_image(
        name,
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D_ARRAY,
        format,
        vk::Extent3D {
            width: tex_size,
            height: tex_size,
            depth: 1,
        },
        mip_levels,
        layers,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
    )?;

    let mut staging_bytes = Vec::new();
    let mut regions = Vec::new();
    for (layer_idx, layer) in layers_data.iter().enumerate() {
        for (mip_idx, mip_data) in layer.mips.iter().enumerate() {
            let offset = staging_bytes.len() as vk::DeviceSize;
            staging_bytes.extend_from_slice(mip_data);
            let msize = (tex_size >> mip_idx).max(1);
            regions.push(vk::BufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip_idx as u32,
                    base_array_layer: layer_idx as u32,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: msize,
                    height: msize,
                    depth: 1,
                },
            });
        }
    }

    let staging = ctx.create_buffer(
        "pbr_tex_staging",
        staging_bytes.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::CpuToGpu,
    )?;
    let ptr = staging
        .allocation
        .as_ref()
        .unwrap()
        .mapped_ptr()
        .unwrap()
        .as_ptr() as *mut u8;
    unsafe {
        std::ptr::copy_nonoverlapping(staging_bytes.as_ptr(), ptr, staging_bytes.len());
    }

    ctx.submit_one_time(|cmd| {
        transition_image(
            &ctx.device,
            cmd,
            img.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        transition_image(
            &ctx.device,
            cmd,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
    })?;
    ctx.destroy_buffer(staging);
    Ok(img)
}

#[allow(clippy::too_many_arguments)]
pub fn transition_aspect(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        });
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn transition_image_mip(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    mip_level: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: mip_level,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm_single_matches_batch_and_aabb_culls_accurately() {
        let cam = DVec3::new(10.0, 20.0, 30.0);
        let sun = Vec3::new(0.4, 0.8, 0.3).normalize();
        let radii = [48.0, 220.0, 1100.0, 4500.0];
        let mats = compute_csm_matrices(cam, sun, 2048, radii);
        for (i, &r) in radii.iter().enumerate() {
            let single = compute_csm_cascade_matrix(cam, sun, 2048, r);
            assert_eq!(single.to_cols_array_2d(), mats[i]);
        }

        let vp0 = Mat4::from_cols_array_2d(&mats[0]);
        // Box around camera-relative origin (inside 48m cascade) must be visible
        assert!(csm_aabb_intersects_clip(
            vp0,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::splat(16.0)
        ));
        // Box touching boundary at +55m with half-extent 10m reaches +45m -> visible
        assert!(csm_aabb_intersects_clip(
            vp0,
            Vec3::new(55.0, 0.0, 0.0),
            Vec3::splat(16.0)
        ));
        // Box 500m away with 16m half-extent is far outside [-48, 48] cascade 0
        assert!(!csm_aabb_intersects_clip(
            vp0,
            Vec3::new(500.0, 0.0, 0.0),
            Vec3::splat(16.0)
        ));
        assert!(!csm_aabb_intersects_clip(
            vp0,
            Vec3::new(0.0, 0.0, -500.0),
            Vec3::splat(16.0)
        ));
        // Box behind light near plane (beyond depth_span along sun_dir) is outside z in [0, 1]
        assert!(!csm_aabb_intersects_clip(
            vp0,
            sun * 5000.0,
            Vec3::splat(16.0)
        ));
    }

    #[test]
    fn csm_cached_translation_preserves_world_projection() {
        let cached_cam = DVec3::new(100.0, -540.0, 200.0);
        let new_cam = DVec3::new(101.8, -539.2, 198.7);
        let sun = Vec3::new(0.3, 0.7, -0.5).normalize();
        let cached_vp = compute_csm_cascade_matrix(cached_cam, sun, 2048, 1100.0);

        let delta = (new_cam - cached_cam).as_vec3();
        let shifted_vp = cached_vp * Mat4::from_translation(delta);

        let world_pt = DVec3::new(450.0, -512.0, -120.0);
        let rel_cached = (world_pt - cached_cam).as_vec3();
        let rel_new = (world_pt - new_cam).as_vec3();

        let p_cached = cached_vp * Vec4::new(rel_cached.x, rel_cached.y, rel_cached.z, 1.0);
        let p_shifted = shifted_vp * Vec4::new(rel_new.x, rel_new.y, rel_new.z, 1.0);
        assert!((p_cached - p_shifted).abs().max_element() < 1e-4);
    }
}
