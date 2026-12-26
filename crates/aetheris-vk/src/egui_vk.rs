//! Native `ash` Vulkan renderer for `egui` diagnostic overlay and UI.

use crate::context::{GpuBuffer, GpuImage, VkContext};
use aetheris_gfx::shaders::{EGUI_FRAG, EGUI_VERT, bytes_to_words};
use ahash::AHashMap;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct EguiGpuVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: u32,
}

struct EguiTexture {
    image: GpuImage,
    set: vk::DescriptorSet,
}

pub struct EguiVkRenderer {
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    textures: AHashMap<egui::TextureId, EguiTexture>,
    vertex_buffers: Vec<Option<GpuBuffer>>,
    index_buffers: Vec<Option<GpuBuffer>>,
}

impl EguiVkRenderer {
    pub fn new(
        ctx: &VkContext,
        color_format: vk::Format,
        frames_in_flight: usize,
    ) -> Result<Self, String> {
        let bindings = [vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        }];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let descriptor_set_layout =
            unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None) }
                .map_err(|e| format!("egui dsl failed: {e}"))?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 64,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(64)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| format!("egui descriptor pool failed: {e}"))?;

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: 8,
        }];
        let set_layouts = [descriptor_set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("egui pipeline layout failed: {e}"))?;

        let vert_words = bytes_to_words(EGUI_VERT);
        let frag_words = bytes_to_words(EGUI_FRAG);
        let vert_mod = unsafe {
            ctx.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                None,
            )
        }
        .map_err(|e| format!("egui vert module failed: {e}"))?;
        let frag_mod = unsafe {
            ctx.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                None,
            )
        }
        .map_err(|e| format!("egui frag module failed: {e}"))?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        ];

        let binding_desc = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<EguiGpuVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attr_desc = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 16,
            },
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding_desc)
            .vertex_attribute_descriptions(&attr_desc);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let formats = [color_format];
        let mut rendering_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(pipeline_layout)
            .push_next(&mut rendering_info);

        let pipeline = unsafe {
            ctx.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        }
        .map_err(|e| format!("egui graphics pipeline failed: {:?}", e.1))?[0];

        unsafe {
            ctx.device.destroy_shader_module(vert_mod, None);
            ctx.device.destroy_shader_module(frag_mod, None);
        }

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { ctx.device.create_sampler(&sampler_info, None) }
            .map_err(|e| format!("egui sampler failed: {e}"))?;

        Ok(Self {
            descriptor_set_layout,
            descriptor_pool,
            pipeline_layout,
            pipeline,
            sampler,
            textures: AHashMap::new(),
            vertex_buffers: (0..frames_in_flight).map(|_| None).collect(),
            index_buffers: (0..frames_in_flight).map(|_| None).collect(),
        })
    }

    pub fn update_textures(
        &mut self,
        ctx: &VkContext,
        delta: &egui::TexturesDelta,
    ) -> Result<(), String> {
        for (id, image_delta) in &delta.set {
            let egui::ImageData::Color(color_img) = &image_delta.image;
            let [w, h] = [color_img.size[0] as u32, color_img.size[1] as u32];
            let mut pixels = Vec::with_capacity((w * h * 4) as usize);
            for p in &color_img.pixels {
                pixels.extend_from_slice(&p.to_array());
            }

            if let Some(pos) = image_delta.pos
                && let Some(existing) = self.textures.get(id)
            {
                self.upload_subimage(
                    ctx,
                    &existing.image,
                    pos[0] as i32,
                    pos[1] as i32,
                    w,
                    h,
                    &pixels,
                )?;
                continue;
            }

            if let Some(old) = self.textures.remove(id) {
                unsafe {
                    let _ = ctx
                        .device
                        .free_descriptor_sets(self.descriptor_pool, &[old.set]);
                }
                ctx.destroy_image(old.image);
            }

            let image = ctx.create_image(
                "egui_tex",
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R8G8B8A8_SRGB,
                vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
                1,
                1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;

            self.upload_full_image(ctx, &image, w, h, &pixels)?;

            let set_layouts = [self.descriptor_set_layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.descriptor_pool)
                .set_layouts(&set_layouts);
            let set = unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }
                .map_err(|e| format!("egui alloc descriptor set failed: {e}"))?[0];
            let img_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: image.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info);
            unsafe {
                ctx.device.update_descriptor_sets(&[write], &[]);
            }
            self.textures.insert(*id, EguiTexture { image, set });
        }

        for id in &delta.free {
            if let Some(old) = self.textures.remove(id) {
                unsafe {
                    let _ = ctx
                        .device
                        .free_descriptor_sets(self.descriptor_pool, &[old.set]);
                }
                ctx.destroy_image(old.image);
            }
        }
        Ok(())
    }

    fn upload_full_image(
        &self,
        ctx: &VkContext,
        image: &GpuImage,
        w: u32,
        h: u32,
        pixels: &[u8],
    ) -> Result<(), String> {
        let staging = ctx.create_buffer(
            "egui_img_staging",
            pixels.len() as vk::DeviceSize,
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
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr, pixels.len());
        }
        ctx.submit_one_time(|cmd| {
            transition_image(
                &ctx.device,
                cmd,
                image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            };
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            transition_image(
                &ctx.device,
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        })?;
        ctx.destroy_buffer(staging);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_subimage(
        &self,
        ctx: &VkContext,
        image: &GpuImage,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
        pixels: &[u8],
    ) -> Result<(), String> {
        let staging = ctx.create_buffer(
            "egui_subimg_staging",
            pixels.len() as vk::DeviceSize,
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
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr, pixels.len());
        }
        ctx.submit_one_time(|cmd| {
            transition_image(
                &ctx.device,
                cmd,
                image.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x, y, z: 0 },
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            };
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            transition_image(
                &ctx.device,
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        })?;
        ctx.destroy_buffer(staging);
        Ok(())
    }

    pub fn record_draw(
        &mut self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        screen_extent: vk::Extent2D,
        pixels_per_point: f32,
        primitives: &[egui::ClippedPrimitive],
    ) -> Result<(), String> {
        let mut all_verts: Vec<EguiGpuVertex> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        struct DrawCmd {
            scissor: vk::Rect2D,
            tex_id: egui::TextureId,
            first_index: u32,
            index_count: u32,
            vertex_offset: i32,
        }
        let mut draws = Vec::new();

        for cp in primitives {
            let egui::epaint::Primitive::Mesh(mesh) = &cp.primitive else {
                continue;
            };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let min_x = (cp.clip_rect.min.x * pixels_per_point).max(0.0).round() as i32;
            let min_y = (cp.clip_rect.min.y * pixels_per_point).max(0.0).round() as i32;
            let max_x = ((cp.clip_rect.max.x * pixels_per_point).round() as i32)
                .min(screen_extent.width as i32);
            let max_y = ((cp.clip_rect.max.y * pixels_per_point).round() as i32)
                .min(screen_extent.height as i32);
            if max_x <= min_x || max_y <= min_y {
                continue;
            }

            let vtx_offset = all_verts.len() as i32;
            let first_index = all_indices.len() as u32;
            for v in &mesh.vertices {
                all_verts.push(EguiGpuVertex {
                    pos: [v.pos.x, v.pos.y],
                    uv: [v.uv.x, v.uv.y],
                    color: u32::from_le_bytes(v.color.to_array()),
                });
            }
            all_indices.extend_from_slice(&mesh.indices);

            draws.push(DrawCmd {
                scissor: vk::Rect2D {
                    offset: vk::Offset2D { x: min_x, y: min_y },
                    extent: vk::Extent2D {
                        width: (max_x - min_x) as u32,
                        height: (max_y - min_y) as u32,
                    },
                },
                tex_id: mesh.texture_id,
                first_index,
                index_count: mesh.indices.len() as u32,
                vertex_offset: vtx_offset,
            });
        }

        if draws.is_empty() {
            return Ok(());
        }

        let vbytes = bytemuck::cast_slice(&all_verts);
        let ibytes = bytemuck::cast_slice(&all_indices);
        ensure_host_buffer(
            ctx,
            &mut self.vertex_buffers[frame_idx],
            "egui_vb",
            vbytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        ensure_host_buffer(
            ctx,
            &mut self.index_buffers[frame_idx],
            "egui_ib",
            ibytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        let vb = self.vertex_buffers[frame_idx].as_ref().unwrap();
        let ib = self.index_buffers[frame_idx].as_ref().unwrap();
        unsafe {
            let vp = vb
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *mut u8;
            std::ptr::copy_nonoverlapping(vbytes.as_ptr(), vp, vbytes.len());
            let ip = ib
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *mut u8;
            std::ptr::copy_nonoverlapping(ibytes.as_ptr(), ip, ibytes.len());
        }

        let screen_pts = [
            screen_extent.width as f32 / pixels_per_point,
            screen_extent.height as f32 / pixels_per_point,
        ];

        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: screen_extent.width as f32,
                height: screen_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            ctx.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&screen_pts),
            );
            ctx.device
                .cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
            ctx.device
                .cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);

            for d in draws {
                let Some(tex) = self.textures.get(&d.tex_id) else {
                    continue;
                };
                ctx.device.cmd_set_scissor(cmd, 0, &[d.scissor]);
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &[tex.set],
                    &[],
                );
                ctx.device.cmd_draw_indexed(
                    cmd,
                    d.index_count,
                    1,
                    d.first_index,
                    d.vertex_offset,
                    0,
                );
            }
        }
        Ok(())
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        for vb in self.vertex_buffers.drain(..).flatten() {
            ctx.destroy_buffer(vb);
        }
        for ib in self.index_buffers.drain(..).flatten() {
            ctx.destroy_buffer(ib);
        }
        for (_, tex) in self.textures.drain() {
            ctx.destroy_image(tex.image);
        }
        unsafe {
            ctx.device.destroy_sampler(self.sampler, None);
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            ctx.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            ctx.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
    }
}

fn ensure_host_buffer(
    ctx: &VkContext,
    slot: &mut Option<GpuBuffer>,
    name: &str,
    needed: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Result<(), String> {
    if let Some(existing) = slot.as_ref()
        && existing.size >= needed
    {
        return Ok(());
    }
    if let Some(old) = slot.take() {
        ctx.destroy_buffer(old);
    }
    let cap = (needed * 3 / 2).max(4096);
    *slot = Some(ctx.create_buffer(name, cap, usage, MemoryLocation::CpuToGpu)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn transition_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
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
