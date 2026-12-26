//! Windowed Vulkan swapchain management with sRGB surface selection and resize handling.

use crate::context::VkContext;
use ash::vk;

pub struct VkSwapchain {
    pub loader: ash::khr::swapchain::Device,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub render_finished: Vec<vk::Semaphore>,
}

impl VkSwapchain {
    pub fn new(ctx: &VkContext, width: u32, height: u32) -> Result<Self, String> {
        let loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
        let mut sc = Self {
            loader,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::Format::B8G8R8A8_SRGB,
            extent: vk::Extent2D { width, height },
            images: Vec::new(),
            views: Vec::new(),
            render_finished: Vec::new(),
        };
        sc.recreate(ctx, width, height)?;
        Ok(sc)
    }

    pub fn recreate(&mut self, ctx: &VkContext, width: u32, height: u32) -> Result<(), String> {
        let surface_loader = ctx
            .surface_loader
            .as_ref()
            .ok_or_else(|| "swapchain requires a surface".to_string())?;

        unsafe {
            let _ = ctx.device.device_wait_idle();
            for v in self.views.drain(..) {
                ctx.device.destroy_image_view(v, None);
            }
            for s in self.render_finished.drain(..) {
                ctx.device.destroy_semaphore(s, None);
            }
        }

        let caps = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(ctx.physical_device, ctx.surface)
        }
        .map_err(|e| format!("surface caps failed: {e}"))?;

        let formats = unsafe {
            surface_loader.get_physical_device_surface_formats(ctx.physical_device, ctx.surface)
        }
        .map_err(|e| format!("surface formats failed: {e}"))?;
        if formats.is_empty() {
            return Err("surface reported zero formats".to_string());
        }

        let chosen_fmt = formats
            .iter()
            .find(|f| {
                (f.format == vk::Format::B8G8R8A8_SRGB || f.format == vk::Format::R8G8B8A8_SRGB)
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .copied()
            .unwrap_or(formats[0]);

        let present_modes = unsafe {
            surface_loader
                .get_physical_device_surface_present_modes(ctx.physical_device, ctx.surface)
        }
        .unwrap_or_default();
        // Prefer FIFO (VSync) so menu and idle loops stay paced without spinning GPU queues.
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::FIFO) {
            vk::PresentModeKHR::FIFO
        } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|&flag| caps.supported_composite_alpha.contains(flag))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        let old_sc = self.swapchain;
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(ctx.surface)
            .min_image_count(image_count)
            .image_format(chosen_fmt.format)
            .image_color_space(chosen_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_sc);

        let new_sc = unsafe { self.loader.create_swapchain(&create_info, None) }
            .map_err(|e| format!("create_swapchain failed: {e}"))?;
        if old_sc != vk::SwapchainKHR::null() {
            unsafe {
                self.loader.destroy_swapchain(old_sc, None);
            }
        }

        let images = unsafe { self.loader.get_swapchain_images(new_sc) }
            .map_err(|e| format!("get_swapchain_images failed: {e}"))?;
        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(chosen_fmt.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let view = unsafe { ctx.device.create_image_view(&view_info, None) }
                .map_err(|e| format!("create swapchain image view failed: {e}"))?;
            views.push(view);
        }

        let mut render_finished = Vec::with_capacity(images.len());
        let sem_info = vk::SemaphoreCreateInfo::default();
        for _ in &images {
            let sem = unsafe { ctx.device.create_semaphore(&sem_info, None) }
                .map_err(|e| format!("create swapchain semaphore failed: {e}"))?;
            render_finished.push(sem);
        }

        self.swapchain = new_sc;
        self.format = chosen_fmt.format;
        self.extent = extent;
        self.images = images;
        self.views = views;
        self.render_finished = render_finished;
        Ok(())
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for s in self.render_finished.drain(..) {
                ctx.device.destroy_semaphore(s, None);
            }
            for v in self.views.drain(..) {
                ctx.device.destroy_image_view(v, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.loader.destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
        }
    }
}
