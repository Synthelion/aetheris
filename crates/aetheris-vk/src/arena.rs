//! GPU mega-buffer arena with coalescing free-list suballocation and persistent
//! power-of-two staging uploads for multi-draw indirect rendering.

use crate::context::{GpuBuffer, VkContext};
use crate::mesher::{BrickMesh, VoxelVertex};
use ash::vk;
use gpu_allocator::MemoryLocation;

const MIN_STAGING_BYTES: vk::DeviceSize = 1024 * 1024;
const MAX_STAGING_BYTES: vk::DeviceSize = 16 * 1024 * 1024;
const VERTEX_STRIDE: u64 = std::mem::size_of::<VoxelVertex>() as u64;
const INDEX_STRIDE: u64 = std::mem::size_of::<u32>() as u64;

#[derive(Clone, Debug)]
pub struct ArenaMeshHandle {
    pub vertex_offset: i32,
    pub first_index: u32,
    pub index_count: u32,
    pub water_first_index: u32,
    pub water_index_count: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    v_offset_bytes: u64,
    v_size_bytes: u64,
    i_offset_bytes: u64,
    i_size_bytes: u64,
    w_offset_bytes: u64,
    w_size_bytes: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct FreeBlock {
    offset: u64,
    size: u64,
}

struct FreeList {
    capacity: u64,
    used: u64,
    blocks: Vec<FreeBlock>,
}

impl FreeList {
    fn new(capacity: u64) -> Self {
        Self {
            capacity,
            used: 0,
            blocks: vec![FreeBlock {
                offset: 0,
                size: capacity,
            }],
        }
    }

    fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 {
            return Some(0);
        }
        debug_assert!(align.is_power_of_two());
        for idx in 0..self.blocks.len() {
            let blk = self.blocks[idx];
            let aligned = (blk.offset + align - 1) & !(align - 1);
            let pad = aligned - blk.offset;
            if blk.size >= pad + size {
                let tail = blk.size - pad - size;
                if pad == 0 && tail == 0 {
                    self.blocks.remove(idx);
                } else if pad == 0 {
                    self.blocks[idx] = FreeBlock {
                        offset: aligned + size,
                        size: tail,
                    };
                } else if tail == 0 {
                    self.blocks[idx] = FreeBlock {
                        offset: blk.offset,
                        size: pad,
                    };
                } else {
                    self.blocks[idx] = FreeBlock {
                        offset: blk.offset,
                        size: pad,
                    };
                    self.blocks.insert(
                        idx + 1,
                        FreeBlock {
                            offset: aligned + size,
                            size: tail,
                        },
                    );
                }
                self.used += size;
                return Some(aligned);
            }
        }
        None
    }

    fn free(&mut self, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.used = self.used.saturating_sub(size);
        let pos = self.blocks.partition_point(|b| b.offset < offset);
        self.blocks.insert(pos, FreeBlock { offset, size });

        if pos + 1 < self.blocks.len()
            && self.blocks[pos].offset + self.blocks[pos].size == self.blocks[pos + 1].offset
        {
            self.blocks[pos].size += self.blocks[pos + 1].size;
            self.blocks.remove(pos + 1);
        }
        if pos > 0
            && self.blocks[pos - 1].offset + self.blocks[pos - 1].size == self.blocks[pos].offset
        {
            self.blocks[pos - 1].size += self.blocks[pos].size;
            self.blocks.remove(pos);
        }
    }
}

#[inline]
fn staging_target_capacity(needed_bytes: vk::DeviceSize) -> vk::DeviceSize {
    needed_bytes
        .clamp(MIN_STAGING_BYTES, MAX_STAGING_BYTES)
        .next_power_of_two()
}

fn wait_and_reset_fence(
    ctx: &VkContext,
    fence: vk::Fence,
    pending: &mut bool,
) -> Result<(), String> {
    if *pending {
        unsafe {
            ctx.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait arena upload fence failed: {e}"))?;
            ctx.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset arena upload fence failed: {e}"))?;
        }
        *pending = false;
    }
    Ok(())
}

struct UploadFlushCtx<'a> {
    ctx: &'a VkContext,
    upload_cmd: vk::CommandBuffer,
    upload_fence: vk::Fence,
    upload_pending: &'a mut bool,
    staging_vk_buf: vk::Buffer,
    staging_ptr: *mut u8,
    staging_cap: vk::DeviceSize,
    v_buf: vk::Buffer,
    i_buf: vk::Buffer,
}

fn flush_copies(
    fc: &mut UploadFlushCtx<'_>,
    v_copies: &mut Vec<vk::BufferCopy>,
    i_copies: &mut Vec<vk::BufferCopy>,
    cursor: &mut u64,
) -> Result<(), String> {
    if v_copies.is_empty() && i_copies.is_empty() {
        return Ok(());
    }
    wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending)?;
    unsafe {
        fc.ctx
            .device
            .reset_command_buffer(fc.upload_cmd, vk::CommandBufferResetFlags::empty())
            .map_err(|e| format!("reset arena upload_cmd failed: {e}"))?;
        fc.ctx
            .device
            .begin_command_buffer(
                fc.upload_cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin arena upload_cmd failed: {e}"))?;

        let pre_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::VERTEX_INPUT)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
        let pre_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&pre_barrier));
        fc.ctx.device.cmd_pipeline_barrier2(fc.upload_cmd, &pre_dep);

        if !v_copies.is_empty() {
            fc.ctx
                .device
                .cmd_copy_buffer(fc.upload_cmd, fc.staging_vk_buf, fc.v_buf, v_copies);
        }
        if !i_copies.is_empty() {
            fc.ctx
                .device
                .cmd_copy_buffer(fc.upload_cmd, fc.staging_vk_buf, fc.i_buf, i_copies);
        }

        let post_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_INPUT)
            .dst_access_mask(
                vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::INDEX_READ,
            );
        let post_dep =
            vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&post_barrier));
        fc.ctx
            .device
            .cmd_pipeline_barrier2(fc.upload_cmd, &post_dep);

        fc.ctx
            .device
            .end_command_buffer(fc.upload_cmd)
            .map_err(|e| format!("end arena upload_cmd failed: {e}"))?;
        let cmds = [fc.upload_cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        fc.ctx
            .device
            .queue_submit(fc.ctx.queue, &[submit], fc.upload_fence)
            .map_err(|e| format!("arena upload queue_submit failed: {e}"))?;
    }
    *fc.upload_pending = true;
    v_copies.clear();
    i_copies.clear();
    *cursor = 0;
    Ok(())
}

pub struct MeshArena {
    vertex_mega_buffer: Option<GpuBuffer>,
    index_mega_buffer: Option<GpuBuffer>,
    staging_buf: Option<GpuBuffer>,
    staging_capacity: vk::DeviceSize,
    upload_cmd: vk::CommandBuffer,
    upload_fence: vk::Fence,
    upload_pending: bool,
    v_free: FreeList,
    i_free: FreeList,
}

impl MeshArena {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        Self::with_capacities(
            ctx,
            ctx.memory_budgets.vertex_arena_bytes,
            ctx.memory_budgets.index_arena_bytes,
        )
    }

    pub fn with_capacities(
        ctx: &VkContext,
        vertex_bytes: u64,
        index_bytes: u64,
    ) -> Result<Self, String> {
        let vertex_bytes = vertex_bytes.max(16 * 1024 * 1024);
        let index_bytes = index_bytes.max(8 * 1024 * 1024);
        let vertex_mega_buffer = ctx.create_buffer(
            "arena_vertex_mega",
            vertex_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        )?;
        let index_mega_buffer = match ctx.create_buffer(
            "arena_index_mega",
            index_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        ) {
            Ok(b) => b,
            Err(e) => {
                ctx.destroy_buffer(vertex_mega_buffer);
                return Err(e);
            }
        };
        let upload_cmd = match unsafe {
            ctx.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(ctx.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(cmds) => cmds[0],
            Err(e) => {
                ctx.destroy_buffer(index_mega_buffer);
                ctx.destroy_buffer(vertex_mega_buffer);
                return Err(format!("alloc arena upload_cmd failed: {e}"));
            }
        };
        let upload_fence = match unsafe {
            ctx.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        } {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    ctx.device
                        .free_command_buffers(ctx.command_pool, &[upload_cmd]);
                }
                ctx.destroy_buffer(index_mega_buffer);
                ctx.destroy_buffer(vertex_mega_buffer);
                return Err(format!("create arena upload_fence failed: {e}"));
            }
        };

        Ok(Self {
            vertex_mega_buffer: Some(vertex_mega_buffer),
            index_mega_buffer: Some(index_mega_buffer),
            staging_buf: None,
            staging_capacity: 0,
            upload_cmd,
            upload_fence,
            upload_pending: false,
            v_free: FreeList::new(vertex_bytes),
            i_free: FreeList::new(index_bytes),
        })
    }

    pub fn upload_meshes_batch(
        &mut self,
        ctx: &VkContext,
        meshes: &[BrickMesh],
    ) -> Result<Vec<ArenaMeshHandle>, String> {
        if meshes.is_empty() {
            return Ok(Vec::new());
        }

        let Some(v_buf) = self.vertex_mega_buffer.as_ref().map(|b| b.buffer) else {
            return Err("MeshArena has been destroyed".into());
        };
        let Some(i_buf) = self.index_mega_buffer.as_ref().map(|b| b.buffer) else {
            return Err("MeshArena has been destroyed".into());
        };

        // Pre-allocate all arena slots first so OOM rolls back cleanly.
        let mut needed_bytes: vk::DeviceSize = 0;
        let mut handles = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            if mesh.vertices.is_empty()
                || (mesh.indices.is_empty() && mesh.water_indices.is_empty())
            {
                handles.push(ArenaMeshHandle {
                    vertex_offset: 0,
                    first_index: 0,
                    index_count: 0,
                    water_first_index: 0,
                    water_index_count: 0,
                    aabb_min: mesh.aabb_min,
                    aabb_max: mesh.aabb_max,
                    v_offset_bytes: 0,
                    v_size_bytes: 0,
                    i_offset_bytes: 0,
                    i_size_bytes: 0,
                    w_offset_bytes: 0,
                    w_size_bytes: 0,
                });
                continue;
            }

            let v_size_bytes = (mesh.vertices.len() as u64) * VERTEX_STRIDE;
            let i_size_bytes = (mesh.indices.len() as u64) * INDEX_STRIDE;
            let w_size_bytes = (mesh.water_indices.len() as u64) * INDEX_STRIDE;

            needed_bytes += v_size_bytes + 16;
            if i_size_bytes > 0 {
                needed_bytes += i_size_bytes + 16;
            }
            if w_size_bytes > 0 {
                needed_bytes += w_size_bytes + 16;
            }

            let Some(v_offset_bytes) = self.v_free.alloc(v_size_bytes, VERTEX_STRIDE) else {
                for h in handles {
                    self.free_mesh(h);
                }
                return Err(format!(
                    "MeshArena vertex buffer out of memory (requested {v_size_bytes} bytes)"
                ));
            };
            let i_offset_bytes = if i_size_bytes > 0 {
                let Some(off) = self.i_free.alloc(i_size_bytes, INDEX_STRIDE) else {
                    self.v_free.free(v_offset_bytes, v_size_bytes);
                    for h in handles {
                        self.free_mesh(h);
                    }
                    return Err(format!(
                        "MeshArena index buffer out of memory (requested {i_size_bytes} bytes)"
                    ));
                };
                off
            } else {
                0
            };
            let w_offset_bytes = if w_size_bytes > 0 {
                let Some(off) = self.i_free.alloc(w_size_bytes, INDEX_STRIDE) else {
                    self.i_free.free(i_offset_bytes, i_size_bytes);
                    self.v_free.free(v_offset_bytes, v_size_bytes);
                    for h in handles {
                        self.free_mesh(h);
                    }
                    return Err(format!(
                        "MeshArena water index buffer out of memory (requested {w_size_bytes} bytes)"
                    ));
                };
                off
            } else {
                0
            };

            handles.push(ArenaMeshHandle {
                vertex_offset: (v_offset_bytes / VERTEX_STRIDE) as i32,
                first_index: if i_size_bytes > 0 {
                    (i_offset_bytes / INDEX_STRIDE) as u32
                } else {
                    0
                },
                index_count: mesh.indices.len() as u32,
                water_first_index: if w_size_bytes > 0 {
                    (w_offset_bytes / INDEX_STRIDE) as u32
                } else {
                    0
                },
                water_index_count: mesh.water_indices.len() as u32,
                aabb_min: mesh.aabb_min,
                aabb_max: mesh.aabb_max,
                v_offset_bytes,
                v_size_bytes,
                i_offset_bytes,
                i_size_bytes,
                w_offset_bytes,
                w_size_bytes,
            });
        }

        if needed_bytes == 0 {
            return Ok(handles);
        }

        if let Err(e) = wait_and_reset_fence(ctx, self.upload_fence, &mut self.upload_pending) {
            for h in handles {
                self.free_mesh(h);
            }
            return Err(e);
        }

        let target_cap = staging_target_capacity(needed_bytes);
        if self.staging_buf.is_none() || self.staging_capacity < target_cap {
            if let Some(old) = self.staging_buf.take() {
                ctx.destroy_buffer(old);
                self.staging_capacity = 0;
            }
            let new_staging = match ctx.create_buffer(
                "arena_staging",
                target_cap,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            ) {
                Ok(b) => b,
                Err(e) => {
                    for h in handles {
                        self.free_mesh(h);
                    }
                    return Err(e);
                }
            };
            self.staging_buf = Some(new_staging);
            self.staging_capacity = target_cap;
        }

        let staging_guard = self
            .staging_buf
            .as_ref()
            .ok_or_else(|| "MeshArena staging buffer missing".to_string())?;
        let staging_vk_buf = staging_guard.buffer;
        let staging_ptr = match staging_guard
            .allocation
            .as_ref()
            .and_then(|a| a.mapped_ptr())
        {
            Some(p) => p.as_ptr() as *mut u8,
            None => {
                for h in handles {
                    self.free_mesh(h);
                }
                return Err("MeshArena staging buffer is not host-mapped".to_string());
            }
        };

        let mut fc = UploadFlushCtx {
            ctx,
            upload_cmd: self.upload_cmd,
            upload_fence: self.upload_fence,
            upload_pending: &mut self.upload_pending,
            staging_vk_buf,
            staging_ptr,
            staging_cap: self.staging_capacity,
            v_buf,
            i_buf,
        };

        let mut staging_cursor: u64 = 0;
        let mut v_copies: Vec<vk::BufferCopy> = Vec::new();
        let mut i_copies: Vec<vk::BufferCopy> = Vec::new();

        let stage_slice = |fc: &mut UploadFlushCtx<'_>,
                           bytes: &[u8],
                           dst_offset: u64,
                           v_copies: &mut Vec<vk::BufferCopy>,
                           i_copies: &mut Vec<vk::BufferCopy>,
                           cursor: &mut u64,
                           is_vertex: bool|
         -> Result<(), String> {
            let mut written = 0usize;
            while written < bytes.len() {
                // Keep staging offsets 16-byte aligned for vkCmdCopyBuffer.
                *cursor = (*cursor + 15) & !15;
                if *cursor >= fc.staging_cap {
                    flush_copies(fc, v_copies, i_copies, cursor)?;
                }
                wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending)?;
                let avail = (fc.staging_cap - *cursor) as usize;
                let chunk = (bytes.len() - written).min(avail);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(written),
                        fc.staging_ptr.add(*cursor as usize),
                        chunk,
                    );
                }
                let copy = vk::BufferCopy {
                    src_offset: *cursor,
                    dst_offset: dst_offset + written as u64,
                    size: chunk as u64,
                };
                if is_vertex {
                    v_copies.push(copy);
                } else {
                    i_copies.push(copy);
                }
                *cursor += chunk as u64;
                written += chunk;

                if written < bytes.len() {
                    flush_copies(fc, v_copies, i_copies, cursor)?;
                }
            }
            Ok(())
        };

        for (mesh, handle) in meshes.iter().zip(handles.iter()) {
            if handle.index_count == 0 && handle.water_index_count == 0 {
                continue;
            }
            let v_bytes = bytemuck::cast_slice::<VoxelVertex, u8>(&mesh.vertices);
            if let Err(e) = stage_slice(
                &mut fc,
                v_bytes,
                handle.v_offset_bytes,
                &mut v_copies,
                &mut i_copies,
                &mut staging_cursor,
                true,
            ) {
                let _ = wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending);
                for h in handles {
                    self.free_mesh(h);
                }
                return Err(e);
            }
            if handle.index_count > 0 {
                let i_bytes = bytemuck::cast_slice::<u32, u8>(&mesh.indices);
                if let Err(e) = stage_slice(
                    &mut fc,
                    i_bytes,
                    handle.i_offset_bytes,
                    &mut v_copies,
                    &mut i_copies,
                    &mut staging_cursor,
                    false,
                ) {
                    let _ = wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending);
                    for h in handles {
                        self.free_mesh(h);
                    }
                    return Err(e);
                }
            }
            if handle.water_index_count > 0 {
                let w_bytes = bytemuck::cast_slice::<u32, u8>(&mesh.water_indices);
                if let Err(e) = stage_slice(
                    &mut fc,
                    w_bytes,
                    handle.w_offset_bytes,
                    &mut v_copies,
                    &mut i_copies,
                    &mut staging_cursor,
                    false,
                ) {
                    let _ = wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending);
                    for h in handles {
                        self.free_mesh(h);
                    }
                    return Err(e);
                }
            }
        }

        if let Err(e) = flush_copies(&mut fc, &mut v_copies, &mut i_copies, &mut staging_cursor) {
            let _ = wait_and_reset_fence(fc.ctx, fc.upload_fence, fc.upload_pending);
            for h in handles {
                self.free_mesh(h);
            }
            return Err(e);
        }

        Ok(handles)
    }

    pub fn free_mesh(&mut self, handle: ArenaMeshHandle) {
        self.v_free.free(handle.v_offset_bytes, handle.v_size_bytes);
        self.i_free.free(handle.i_offset_bytes, handle.i_size_bytes);
        self.i_free.free(handle.w_offset_bytes, handle.w_size_bytes);
    }

    #[inline]
    pub fn vertex_buffer(&self) -> vk::Buffer {
        self.vertex_mega_buffer
            .as_ref()
            .map_or(vk::Buffer::null(), |b| b.buffer)
    }

    #[inline]
    pub fn index_buffer(&self) -> vk::Buffer {
        self.index_mega_buffer
            .as_ref()
            .map_or(vk::Buffer::null(), |b| b.buffer)
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.v_free.used + self.i_free.used
    }

    #[inline]
    pub fn vertex_used_bytes(&self) -> u64 {
        self.v_free.used
    }

    #[inline]
    pub fn index_used_bytes(&self) -> u64 {
        self.i_free.used
    }

    #[inline]
    pub fn max_utilization_ratio(&self) -> f64 {
        let v_ratio = self.v_free.used as f64 / self.v_free.capacity.max(1) as f64;
        let i_ratio = self.i_free.used as f64 / self.i_free.capacity.max(1) as f64;
        v_ratio.max(i_ratio)
    }

    #[inline]
    pub fn capacity_bytes(&self) -> u64 {
        self.v_free.capacity + self.i_free.capacity
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        if self.upload_fence != vk::Fence::null() {
            let _ = wait_and_reset_fence(ctx, self.upload_fence, &mut self.upload_pending);
        }
        if let Some(buf) = self.staging_buf.take() {
            ctx.destroy_buffer(buf);
        }
        self.staging_capacity = 0;
        if let Some(buf) = self.index_mega_buffer.take() {
            ctx.destroy_buffer(buf);
        }
        if let Some(buf) = self.vertex_mega_buffer.take() {
            ctx.destroy_buffer(buf);
        }
        unsafe {
            if self.upload_fence != vk::Fence::null() {
                ctx.device.destroy_fence(self.upload_fence, None);
                self.upload_fence = vk::Fence::null();
            }
            if self.upload_cmd != vk::CommandBuffer::null() {
                ctx.device
                    .free_command_buffers(ctx.command_pool, &[self.upload_cmd]);
                self.upload_cmd = vk::CommandBuffer::null();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_list_alloc_and_three_way_coalesce() {
        let mut fl = FreeList::new(1024);
        let a = fl.alloc(128, 16).unwrap();
        let b = fl.alloc(256, 16).unwrap();
        let c = fl.alloc(128, 16).unwrap();
        assert_eq!((a, b, c), (0, 128, 384));
        assert_eq!(fl.used, 512);

        // Free outer blocks first, then middle -> must coalesce all into a single 1024 block
        fl.free(a, 128);
        fl.free(c, 128);
        fl.free(b, 256);
        assert_eq!(fl.used, 0);
        assert_eq!(
            fl.blocks,
            vec![FreeBlock {
                offset: 0,
                size: 1024
            }]
        );
    }

    #[test]
    fn free_list_respects_alignment_and_oom() {
        let mut fl = FreeList::new(64);
        let p0 = fl.alloc(4, 4).unwrap();
        assert_eq!(p0, 0);
        let p1 = fl.alloc(16, 16).unwrap();
        assert_eq!(p1, 16);
        assert!(fl.alloc(48, 16).is_none());
        fl.free(p0, 4);
        fl.free(p1, 16);
        assert_eq!(
            fl.blocks,
            vec![FreeBlock {
                offset: 0,
                size: 64
            }]
        );
    }

    #[test]
    fn staging_capacity_scales_and_caps_under_vram_budget() {
        assert_eq!(staging_target_capacity(1024), MIN_STAGING_BYTES);
        assert_eq!(staging_target_capacity(1024 * 1024), 1024 * 1024);
        assert_eq!(staging_target_capacity(3 * 1024 * 1024), 4 * 1024 * 1024);
        assert_eq!(staging_target_capacity(9 * 1024 * 1024), 16 * 1024 * 1024);
        assert_eq!(
            staging_target_capacity(200 * 1024 * 1024),
            MAX_STAGING_BYTES
        );
    }

    #[test]
    fn persistent_staging_buffer_reuses_and_grows_cleanly() {
        let ctx = VkContext::new_headless().expect("headless VkContext");
        let mut arena = MeshArena::new(&ctx).expect("MeshArena::new");
        assert!(arena.staging_buf.is_none());
        assert_eq!(arena.staging_capacity, 0);

        let empty = vec![BrickMesh::default()];
        let h_empty = arena.upload_meshes_batch(&ctx, &empty).unwrap();
        assert_eq!(h_empty.len(), 1);
        assert_eq!(h_empty[0].index_count, 0);
        assert!(arena.staging_buf.is_none());

        let small_mesh = BrickMesh {
            vertices: vec![VoxelVertex::default(); 64],
            indices: vec![0, 1, 2, 2, 3, 0],
            aabb_max: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        let h1 = arena
            .upload_meshes_batch(&ctx, std::slice::from_ref(&small_mesh))
            .unwrap();
        assert_eq!(arena.staging_capacity, MIN_STAGING_BYTES);
        let first_staging_handle = arena.staging_buf.as_ref().unwrap().buffer;

        let h2 = arena
            .upload_meshes_batch(&ctx, std::slice::from_ref(&small_mesh))
            .unwrap();
        assert_eq!(arena.staging_capacity, MIN_STAGING_BYTES);
        assert_eq!(
            arena.staging_buf.as_ref().unwrap().buffer,
            first_staging_handle
        );

        let medium_mesh = BrickMesh {
            vertices: vec![VoxelVertex::default(); 100_000],
            indices: vec![0; 150_000],
            aabb_max: [32.0, 32.0, 32.0],
            ..Default::default()
        };
        let h3 = arena.upload_meshes_batch(&ctx, &[medium_mesh]).unwrap();
        assert_eq!(arena.staging_capacity, 4 * 1024 * 1024);
        assert_eq!(arena.staging_buf.as_ref().unwrap().size, 4 * 1024 * 1024);

        for h in h1.into_iter().chain(h2).chain(h3) {
            arena.free_mesh(h);
        }
        assert_eq!(arena.used_bytes(), 0);
        arena.destroy(&ctx);
    }
}
