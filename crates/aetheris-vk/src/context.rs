//! Native `ash` Vulkan 1.3 context with `gpu-allocator`, `VK_EXT_memory_budget`,
//! and one-time transfer/compute helpers.

use aetheris_core::{MemoryBudgets, detect_system_ram_bytes};
use ash::vk;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::{AllocatorDebugSettings, MemoryLocation};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default)]
pub struct VramStats {
    pub allocator_used_bytes: u64,
    pub driver_usage_bytes: u64,
    pub driver_budget_bytes: u64,
}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub allocation: Option<Allocation>,
    pub size: vk::DeviceSize,
}

pub struct GpuImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub layers: u32,
}

pub struct VkContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub surface_loader: Option<ash::khr::surface::Instance>,
    pub surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    pub gpu_name: String,
    pub device_vram_bytes: u64,
    pub max_sampler_anisotropy: f32,
    pub has_sampler_anisotropy: bool,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
    pub has_memory_budget: bool,
    pub memory_budgets: MemoryBudgets,
    pub queue_family_index: u32,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
    pub allocator: std::sync::Mutex<Option<Allocator>>,
    pub allocated_bytes: Arc<Mutex<u64>>,
}

impl VkContext {
    pub fn new_headless() -> Result<Self, String> {
        Self::new_headless_with_gpu(None)
    }

    pub fn new_headless_with_gpu(gpu_filter: Option<&str>) -> Result<Self, String> {
        Self::new_internal(None, None, gpu_filter)
    }

    pub fn new_windowed(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
    ) -> Result<Self, String> {
        Self::new_windowed_with_gpu(display_handle, window_handle, None)
    }

    pub fn new_windowed_with_gpu(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
        gpu_filter: Option<&str>,
    ) -> Result<Self, String> {
        Self::new_internal(Some(display_handle), Some(window_handle), gpu_filter)
    }

    fn new_internal(
        display_handle: Option<RawDisplayHandle>,
        window_handle: Option<RawWindowHandle>,
        gpu_filter: Option<&str>,
    ) -> Result<Self, String> {
        let env_gpu = std::env::var("AETHERIS_GPU").ok();
        let active_filter = gpu_filter
            .or_else(|| env_gpu.as_deref().map(str::trim).filter(|s| !s.is_empty()))
            .map(|s| s.to_ascii_lowercase());
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("ash load failed: {e}"))?;

        let app_name = c"Aetheris";
        let engine_name = c"AetherisEngine";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut instance_exts: Vec<*const i8> = Vec::new();
        if let Some(dh) = display_handle {
            let exts = ash_window::enumerate_required_extensions(dh)
                .map_err(|e| format!("enumerate_required_extensions failed: {e}"))?;
            instance_exts.extend_from_slice(exts);
        }

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_exts);

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("create_instance failed: {e}"))?;

        let (surface_loader, surface) = match (display_handle, window_handle) {
            (Some(dh), Some(wh)) => {
                let loader = ash::khr::surface::Instance::new(&entry, &instance);
                let surf = unsafe { ash_window::create_surface(&entry, &instance, dh, wh, None) }
                    .map_err(|e| format!("create_surface failed: {e}"))?;
                (Some(loader), surf)
            }
            _ => (None, vk::SurfaceKHR::null()),
        };

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
        if physical_devices.is_empty() {
            return Err("No Vulkan physical devices found".into());
        }

        struct CandidateDevice {
            pdev: vk::PhysicalDevice,
            qf: u32,
            props: vk::PhysicalDeviceProperties,
            name: String,
            vram_bytes: u64,
            has_anisotropy: bool,
            has_timestamps: bool,
            score: u64,
            matched_filter: bool,
        }

        let mut candidates: Vec<CandidateDevice> = Vec::new();
        for &pdev in &physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }

            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let f10 = {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut f12)
                    .push_next(&mut f13);
                unsafe {
                    instance.get_physical_device_features2(pdev, &mut f2);
                }
                f2.features
            };
            if f10.multi_draw_indirect == 0
                || f10.draw_indirect_first_instance == 0
                || f10.shader_clip_distance == 0
                || f13.shader_demote_to_helper_invocation == 0
                || f12.draw_indirect_count == 0
                || f13.dynamic_rendering == 0
                || f13.synchronization2 == 0
            {
                continue;
            }

            let qfs = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let mut found_qf = None;
            for (i, qf) in qfs.iter().enumerate() {
                let supports_gfx_compute = qf
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
                let supports_surface = if let Some(ref sl) = surface_loader {
                    unsafe { sl.get_physical_device_surface_support(pdev, i as u32, surface) }
                        .unwrap_or(false)
                } else {
                    true
                };
                if supports_gfx_compute && supports_surface {
                    found_qf = Some(i as u32);
                    break;
                }
            }
            let Some(qf) = found_qf else {
                continue;
            };

            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let mut vram_bytes = 0u64;
            for heap in mem_props
                .memory_heaps
                .iter()
                .take(mem_props.memory_heap_count as usize)
            {
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    vram_bytes += heap.size;
                }
            }

            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let type_score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 10_000,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 5_000,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2_000,
                vk::PhysicalDeviceType::CPU => 100,
                _ => 500,
            };
            let has_anisotropy = f10.sampler_anisotropy != 0;
            let has_timestamps =
                qfs[qf as usize].timestamp_valid_bits > 0 && props.limits.timestamp_period > 0.0;
            let matched_filter = active_filter
                .as_ref()
                .is_some_and(|flt| name.to_ascii_lowercase().contains(flt));

            let vram_gib_score = (vram_bytes / (1024 * 1024 * 1024)) * 100;
            let mut score = type_score + vram_gib_score;
            if matched_filter {
                score += 100_000;
            }

            candidates.push(CandidateDevice {
                pdev,
                qf,
                props,
                name,
                vram_bytes,
                has_anisotropy,
                has_timestamps,
                score,
                matched_filter,
            });
        }

        if let Some(ref flt) = active_filter
            && !candidates.iter().any(|c| c.matched_filter)
        {
            let avail: Vec<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
            return Err(format!(
                "No eligible Vulkan 1.3 device matched GPU filter '{flt}'. Available: {avail:?}"
            ));
        }

        let best = candidates
            .into_iter()
            .max_by_key(|c| c.score)
            .ok_or_else(|| {
                "No eligible Vulkan 1.3 device: require dynamic rendering, synchronization2, multiDrawIndirect, drawIndirectCount, drawIndirectFirstInstance, shaderClipDistance and shaderDemoteToHelperInvocation"
                    .to_string()
            })?;

        let physical_device = best.pdev;
        let queue_family_index = best.qf;
        let gpu_name = best.name;
        let device_vram_bytes = best.vram_bytes;
        let max_sampler_anisotropy = if best.has_anisotropy {
            best.props.limits.max_sampler_anisotropy.max(1.0)
        } else {
            1.0
        };
        let has_sampler_anisotropy = best.has_anisotropy;
        let has_timestamps = best.has_timestamps;
        let timestamp_period_ns = best.props.limits.timestamp_period;
        let memory_budgets = MemoryBudgets::for_hardware(
            detect_system_ram_bytes(),
            (device_vram_bytes > 0).then_some(device_vram_bytes),
        );

        let ext_props = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .unwrap_or_default();
        let has_ext = |name: &CStr| -> bool {
            ext_props
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name)
        };
        let has_memory_budget = has_ext(ash::ext::memory_budget::NAME);

        let mut device_exts: Vec<*const i8> = Vec::new();
        if surface_loader.is_some() {
            device_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if has_memory_budget {
            device_exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }

        let queue_priority = [1.0_f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priority)];

        let mut features12 =
            vk::PhysicalDeviceVulkan12Features::default().draw_indirect_count(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .shader_demote_to_helper_invocation(true)
            .synchronization2(true);
        let features10 = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(has_sampler_anisotropy)
            .multi_draw_indirect(true)
            .draw_indirect_first_instance(true)
            .shader_clip_distance(true);
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .features(features10)
            .push_next(&mut features12)
            .push_next(&mut features13);

        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_exts)
            .push_next(&mut features2);

        let device = unsafe { instance.create_device(physical_device, &dev_info, None) }
            .map_err(|e| format!("create_device failed: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family_index);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("create_command_pool failed: {e}"))?;

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .map_err(|e| format!("gpu-allocator init failed: {e}"))?;

        Ok(Self {
            entry,
            instance,
            surface_loader,
            surface,
            physical_device,
            gpu_name,
            device_vram_bytes,
            max_sampler_anisotropy,
            has_sampler_anisotropy,
            has_timestamps,
            timestamp_period_ns,
            has_memory_budget,
            memory_budgets,
            queue_family_index,
            device,
            queue,
            command_pool,
            allocator: Mutex::new(Some(allocator)),
            allocated_bytes: Arc::new(Mutex::new(0)),
        })
    }

    pub fn query_vram_stats(&self) -> VramStats {
        let allocator_used_bytes = *self.allocated_bytes.lock().unwrap();
        let mut driver_usage_bytes = 0u64;
        let mut driver_budget_bytes = 0u64;

        if self.has_memory_budget {
            let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mem_props = {
                let mut mem_props2 =
                    vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
                unsafe {
                    self.instance.get_physical_device_memory_properties2(
                        self.physical_device,
                        &mut mem_props2,
                    );
                }
                mem_props2.memory_properties
            };
            let heap_count = mem_props.memory_heap_count as usize;
            for i in 0..heap_count {
                let heap = mem_props.memory_heaps[i];
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    driver_usage_bytes += budget_props.heap_usage[i];
                    driver_budget_bytes += budget_props.heap_budget[i];
                }
            }
        }
        VramStats {
            allocator_used_bytes,
            driver_usage_bytes,
            driver_budget_bytes,
        }
    }

    pub fn create_buffer(
        &self,
        name: &str,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<GpuBuffer, String> {
        let info = vk::BufferCreateInfo::default()
            .size(size.max(16))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| format!("create_buffer({name}) failed: {e}"))?;
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let alloc = self
            .allocator
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name,
                requirements: reqs,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| format!("allocate buffer({name}) failed: {e}"))?;

        unsafe {
            self.device
                .bind_buffer_memory(buffer, alloc.memory(), alloc.offset())
        }
        .map_err(|e| format!("bind_buffer_memory({name}) failed: {e}"))?;

        *self.allocated_bytes.lock().unwrap() += alloc.size();
        Ok(GpuBuffer {
            buffer,
            allocation: Some(alloc),
            size: size.max(16),
        })
    }

    pub fn destroy_buffer(&self, mut buf: GpuBuffer) {
        if let Some(alloc) = buf.allocation.take() {
            let sz = alloc.size();
            if let Some(a) = self.allocator.lock().unwrap().as_mut() {
                let _ = a.free(alloc);
            }
            let mut guard = self.allocated_bytes.lock().unwrap();
            *guard = guard.saturating_sub(sz);
        }
        unsafe {
            self.device.destroy_buffer(buf.buffer, None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_image(
        &self,
        name: &str,
        image_type: vk::ImageType,
        view_type: vk::ImageViewType,
        format: vk::Format,
        extent: vk::Extent3D,
        mip_levels: u32,
        layers: u32,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<GpuImage, String> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(image_type)
            .format(format)
            .extent(extent)
            .mip_levels(mip_levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { self.device.create_image(&img_info, None) }
            .map_err(|e| format!("create_image({name}) failed: {e}"))?;
        let reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let alloc = self
            .allocator
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name,
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::DedicatedImage(image),
            })
            .map_err(|e| format!("allocate image({name}) failed: {e}"))?;
        unsafe {
            self.device
                .bind_image_memory(image, alloc.memory(), alloc.offset())
        }
        .map_err(|e| format!("bind_image_memory({name}) failed: {e}"))?;

        *self.allocated_bytes.lock().unwrap() += alloc.size();

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: layers,
            });
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(|e| format!("create_image_view({name}) failed: {e}"))?;

        Ok(GpuImage {
            image,
            view,
            allocation: Some(alloc),
            format,
            extent,
            mip_levels,
            layers,
        })
    }

    /// Create a 2D image view targeting a single mip level (useful for Hi-Z storage/sampled views).
    pub fn create_image_mip_view(
        device: &ash::Device,
        image: vk::Image,
        format: vk::Format,
        mip_level: u32,
    ) -> Result<vk::ImageView, String> {
        create_image_mip_view(device, image, format, mip_level)
    }

    pub fn destroy_image(&self, mut img: GpuImage) {
        unsafe {
            self.device.destroy_image_view(img.view, None);
        }
        if let Some(alloc) = img.allocation.take() {
            let sz = alloc.size();
            if let Some(a) = self.allocator.lock().unwrap().as_mut() {
                let _ = a.free(alloc);
            }
            let mut guard = self.allocated_bytes.lock().unwrap();
            *guard = guard.saturating_sub(sz);
        }
        unsafe {
            self.device.destroy_image(img.image, None);
        }
    }

    pub fn submit_one_time<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<(), String> {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| format!("alloc cmd failed: {e}"))?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin_info)
                .map_err(|e| format!("begin cmd failed: {e}"))?;
        }
        f(cmd);
        unsafe {
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end cmd failed: {e}"))?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())
                .map_err(|e| format!("queue_submit failed: {e}"))?;
            self.device
                .queue_wait_idle(self.queue)
                .map_err(|e| format!("queue_wait_idle failed: {e}"))?;
            self.device.free_command_buffers(self.command_pool, &cmds);
        }
        Ok(())
    }

    pub fn upload_gpu_buffer(
        &self,
        name: &str,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer, String> {
        let size = (data.len() as vk::DeviceSize).max(16);
        let staging = self.create_buffer(
            "staging_upload",
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?;
        if !data.is_empty() {
            let ptr = staging
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            }
        }
        let dst = self.create_buffer(
            name,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        )?;
        self.submit_one_time(|cmd| {
            let copy = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            };
            unsafe {
                self.device
                    .cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &[copy]);
            }
        })?;
        self.destroy_buffer(staging);
        Ok(dst)
    }
}

/// Create a 2D image view targeting a single mip level (useful for Hi-Z per-mip storage/sampled views).
pub fn create_image_mip_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    mip_level: u32,
) -> Result<vk::ImageView, String> {
    let aspect_mask = match format {
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    };
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: mip_level,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe { device.create_image_view(&view_info, None) }
        .map_err(|e| format!("create_image_mip_view(mip={mip_level}) failed: {e}"))
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
        }
        if let Ok(mut guard) = self.allocator.lock() {
            drop(guard.take());
        }
        unsafe {
            self.device.destroy_device(None);
            if let Some(ref sl) = self.surface_loader
                && self.surface != vk::SurfaceKHR::null()
            {
                sl.destroy_surface(self.surface, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
