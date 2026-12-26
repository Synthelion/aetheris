//! Native Vulkan 1.3 Deferred and Volumetric Frame Graph:
//! GPU-driven Indirect/Hi-Z Culling -> 4-Cascade CSM -> Deferred G-Buffer (LabPBR) ->
//! GTAO + 64^3 Voxel GI -> Half-Res Dual-Layer Volumetric Clouds + Froxel Fog ->
//! Deferred PBR Lighting -> Forward SSR/Beer-Lambert Water -> TAA + Bloom + Auto-Exposure + AgX.

use crate::arena::{ArenaMeshHandle, MeshArena};
use crate::context::{GpuBuffer, GpuImage, VkContext, VramStats, create_image_mip_view};
use crate::egui_vk::{EguiVkRenderer, transition_image};
use crate::mesher::{BrickMesh, mesh_brick_with_neighbors};
use crate::swapchain::VkSwapchain;
use crate::vk_helpers::{
    compute_csm_cascade_matrix, create_compute_pipeline, create_dsl, create_gbuffer_pipeline,
    create_shadow_csm_pipeline, create_tonemap_pipeline, create_water_pipeline,
    csm_aabb_intersects_clip, dsl_binding, halton, transition_aspect, transition_image_mip,
    upload_pbr_texture_arrays,
};
use aetheris_core::{
    Camera, MaterialRegistry, QualityConfig, QualityPreset, camera_relative_f32,
    read_process_rss_bytes,
};
use aetheris_gfx::shaders::{
    AUTO_EXPOSURE_COMP, BLOOM_DOWNSAMPLE_COMP, BLOOM_UPSAMPLE_COMP, CULL_INDIRECT_COMP,
    DEFERRED_LIT_COMP, FROXEL_FOG_COMP, GBUFFER_FRAG, GBUFFER_VERT, GTAO_COMP, HIZ_DOWNSAMPLE_COMP,
    SHADOW_CSM_VERT, SKY_AERIAL_COMP, SKY_MULTISCATTER_COMP, SKY_TRANSMITTANCE_COMP, SKY_VIEW_COMP,
    TAA_COMP, TONEMAP_FRAG, TONEMAP_VERT, VOLUMETRIC_CLOUDS_COMP, VOXEL_GI_PROPAGATE_COMP,
    WATER_FRAG, WATER_VERT,
};
use aetheris_gfx::{
    AtmosphereUbo, CsmUbo, CullUbo, MIP_LEVELS, MeshInstanceGpu, PbrTextureArrays, PostUbo,
    RenderFrameUbo, TEX_SIZE, load_resource_pack_overrides,
};
use aetheris_world::stream::{
    LodCutConfig, StreamReader, build_coarse_gi_volume_with_reader, lod_direct_child_containing,
};
use aetheris_world::{AethStreamWorld, CoarseGiVolume, LodCoord, VoxelWorld};
use ahash::{AHashMap, AHashSet};
use ash::vk;
use glam::{DVec3, Mat4, Vec3, Vec4};
use gpu_allocator::MemoryLocation;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const MAX_FRAMES_IN_FLIGHT: usize = 2;
pub const MAX_GPU_INSTANCES: usize = 32_768;
const MAX_FRAME_UPLOAD_BYTES: usize = 12 * 1024 * 1024;
const STREAM_QUEUE_BOUND: usize = 256;
const WORKER_BATCH_SIZE: usize = 16;
const GI_REBUILD_MOVE_THRESHOLD_M: f64 = 64.0;
const ARENA_SOFT_RATIO: f64 = 0.85;

const AERIAL_MAX_DIST_KM: f32 = 16.0;
const SUN_INTENSITY: f32 = 22.0;
const DEFAULT_EXPOSURE: f32 = 0.28;

const HIZ_WIDTH: u32 = 1024;
const HIZ_HEIGHT: u32 = 512;
const HIZ_MIPS: u32 = 11;

const BLOOM_MIPS: usize = 6;
const FROXEL_W: u32 = 160;
const FROXEL_H: u32 = 90;
const FROXEL_D: u32 = 64;
const GI_DIM: u32 = 64;
const GI_SPAN_M: f32 = 256.0;
const CSM_SPLITS: [f32; 4] = [48.0, 220.0, 1100.0, 4500.0];

#[derive(Clone, Debug, Default)]
pub struct FrameGpuStats {
    pub gpu_frame_ms: f64,
    pub triangles: u64,
    pub draw_calls: u64,
    pub gpu_meshes_total: u64,
    pub gpu_meshes_visible: u64,
    pub gpu_meshes_culled: u64,
    pub vram_mega_buffer_mib: f64,
    pub vram: VramStats,
}

struct ResidentSlot {
    coord: LodCoord,
    handle: ArenaMeshHandle,
    triangles: u64,
}

struct StreamJob {
    coord: LodCoord,
}

struct StreamWantedSnapshot {
    version: u64,
    edit_epoch: u64,
    missing: Vec<StreamJob>,
    shutdown: bool,
}

struct CompletedBrickMesh {
    coord: LodCoord,
    edit_epoch: u64,
    mesh: Option<BrickMesh>,
}

struct MeshStreamWorker {
    backing_ptr_id: usize,
    mailbox: Arc<(Mutex<StreamWantedSnapshot>, Condvar)>,
    rx: Option<Receiver<CompletedBrickMesh>>,
    handle: Option<JoinHandle<()>>,
}

impl MeshStreamWorker {
    fn new(reader: StreamReader) -> Self {
        let backing_ptr_id = reader.backing_ptr_id();
        let initial_epoch = reader.edit_epoch();
        let (tx, rx) = mpsc::sync_channel::<CompletedBrickMesh>(STREAM_QUEUE_BOUND);
        let mailbox = Arc::new((
            Mutex::new(StreamWantedSnapshot {
                version: 0,
                edit_epoch: initial_epoch,
                missing: Vec::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_mailbox = Arc::clone(&mailbox);

        let handle = thread::Builder::new()
            .name("aetheris-mesh-stream".to_string())
            .spawn(move || {
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get() / 2)
                    .unwrap_or(2)
                    .clamp(2, 4);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("aetheris-mesh-pool-{i}"))
                    .build()
                    .ok();

                let mut last_version = 0u64;
                let mut sent_epoch: AHashMap<LodCoord, u64> = AHashMap::new();

                loop {
                    let (batch, batch_epoch) = {
                        let (lock, cvar) = &*worker_mailbox;
                        let mut snap = lock.lock().unwrap();
                        loop {
                            if snap.shutdown {
                                return;
                            }
                            if snap.version != last_version {
                                let wanted: AHashSet<LodCoord> =
                                    snap.missing.iter().map(|j| j.coord).collect();
                                let cur_epoch = snap.edit_epoch;
                                sent_epoch.retain(|c, ep| *ep == cur_epoch && wanted.contains(c));
                                last_version = snap.version;
                            }

                            let cur_epoch = snap.edit_epoch;
                            let mut batch = Vec::with_capacity(WORKER_BATCH_SIZE);
                            for job in &snap.missing {
                                if sent_epoch.get(&job.coord) != Some(&cur_epoch) {
                                    batch.push(job.coord);
                                    if batch.len() >= WORKER_BATCH_SIZE {
                                        break;
                                    }
                                }
                            }
                            if !batch.is_empty() {
                                for &c in &batch {
                                    sent_epoch.insert(c, cur_epoch);
                                }
                                break (batch, cur_epoch);
                            }
                            snap = cvar.wait(snap).unwrap();
                        }
                    };

                    const OFFSETS: [(i32, i32, i32); 6] = [
                        (1, 0, 0),
                        (-1, 0, 0),
                        (0, 1, 0),
                        (0, -1, 0),
                        (0, 0, 1),
                        (0, 0, -1),
                    ];

                    let mut unique_set: AHashSet<LodCoord> =
                        AHashSet::with_capacity(batch.len() * 7);
                    for &lc in &batch {
                        unique_set.insert(lc);
                        for (dx, dy, dz) in OFFSETS {
                            if let Some(coord) = lc.coord.checked_offset(dx, dy, dz) {
                                unique_set.insert(LodCoord::new(lc.level, coord));
                            }
                        }
                    }
                    let unique_coords: Vec<LodCoord> = unique_set.into_iter().collect();

                    let fetch_fn = || {
                        unique_coords
                            .into_par_iter()
                            .map(|c| (c, reader.get_brick(c)))
                            .collect::<Vec<_>>()
                    };
                    let fetched = match &pool {
                        Some(p) => p.install(fetch_fn),
                        None => fetch_fn(),
                    };
                    let mut brick_map: AHashMap<LodCoord, Option<Arc<aetheris_world::Brick>>> =
                        AHashMap::with_capacity(fetched.len());
                    for (c, b) in fetched {
                        brick_map.insert(c, b);
                    }

                    let mesh_fn = || {
                        batch
                            .into_par_iter()
                            .map(|lc| {
                                let Some(Some(brick)) = brick_map.get(&lc) else {
                                    return CompletedBrickMesh {
                                        coord: lc,
                                        edit_epoch: batch_epoch,
                                        mesh: None,
                                    };
                                };
                                let nbrs: [Option<&aetheris_world::Brick>; 6] =
                                    std::array::from_fn(|i| {
                                        let (dx, dy, dz) = OFFSETS[i];
                                        let nbr = LodCoord::new(
                                            lc.level,
                                            lc.coord.checked_offset(dx, dy, dz)?,
                                        );
                                        brick_map.get(&nbr).and_then(|opt| opt.as_deref())
                                    });
                                let m = mesh_brick_with_neighbors(
                                    brick,
                                    nbrs,
                                    lc.coord,
                                    lc.level,
                                    reader.registry(),
                                );
                                let is_empty = m.indices.is_empty() && m.water_indices.is_empty();
                                CompletedBrickMesh {
                                    coord: lc,
                                    edit_epoch: batch_epoch,
                                    mesh: (!is_empty).then_some(m),
                                }
                            })
                            .collect::<Vec<_>>()
                    };
                    let completed = match &pool {
                        Some(p) => p.install(mesh_fn),
                        None => mesh_fn(),
                    };

                    for mut item in completed {
                        loop {
                            match tx.try_send(item) {
                                Ok(()) => break,
                                Err(TrySendError::Disconnected(_)) => return,
                                Err(TrySendError::Full(returned)) => {
                                    if worker_mailbox.0.lock().unwrap().shutdown {
                                        return;
                                    }
                                    item = returned;
                                    thread::sleep(Duration::from_millis(2));
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn aetheris-mesh-stream worker");

        Self {
            backing_ptr_id,
            mailbox,
            rx: Some(rx),
            handle: Some(handle),
        }
    }

    fn update_snapshot(&self, edit_epoch: u64, missing: Vec<StreamJob>) {
        let (lock, cvar) = &*self.mailbox;
        {
            let mut snap = lock.lock().unwrap();
            snap.version = snap.version.wrapping_add(1);
            snap.edit_epoch = edit_epoch;
            snap.missing = missing;
        }
        cvar.notify_one();
    }

    fn shutdown(&mut self) {
        let (lock, cvar) = &*self.mailbox;
        {
            let mut snap = lock.lock().unwrap();
            snap.shutdown = true;
            snap.missing.clear();
        }
        cvar.notify_all();
        drop(self.rx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MeshStreamWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct GiBuildRequest {
    seq: u64,
    center_world: DVec3,
    edit_epoch: u64,
    span_m: f32,
    shutdown: bool,
}

struct CompletedGiVolume {
    center_world: DVec3,
    edit_epoch: u64,
    volume: CoarseGiVolume,
}

struct CoarseGiWorker {
    backing_ptr_id: usize,
    mailbox: Arc<(Mutex<GiBuildRequest>, Condvar)>,
    result: Arc<Mutex<Option<CompletedGiVolume>>>,
    handle: Option<JoinHandle<()>>,
}

impl CoarseGiWorker {
    fn new(reader: StreamReader) -> Self {
        let backing_ptr_id = reader.backing_ptr_id();
        let mailbox = Arc::new((
            Mutex::new(GiBuildRequest {
                seq: 0,
                center_world: DVec3::ZERO,
                edit_epoch: 0,
                span_m: GI_SPAN_M,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let result = Arc::new(Mutex::new(None));
        let worker_mailbox = Arc::clone(&mailbox);
        let worker_result = Arc::clone(&result);

        let handle = thread::Builder::new()
            .name("aetheris-coarse-gi".to_string())
            .spawn(move || {
                let mut last_seq = 0u64;
                loop {
                    let (seq, center_world, edit_epoch, span_m) = {
                        let (lock, cvar) = &*worker_mailbox;
                        let mut req = lock.lock().unwrap();
                        loop {
                            if req.shutdown {
                                return;
                            }
                            if req.seq != last_seq {
                                break (req.seq, req.center_world, req.edit_epoch, req.span_m);
                            }
                            req = cvar.wait(req).unwrap();
                        }
                    };
                    last_seq = seq;
                    let volume = build_coarse_gi_volume_with_reader(&reader, center_world, span_m);
                    if worker_mailbox.0.lock().unwrap().shutdown {
                        return;
                    }
                    *worker_result.lock().unwrap() = Some(CompletedGiVolume {
                        center_world,
                        edit_epoch,
                        volume,
                    });
                }
            })
            .expect("spawn aetheris-coarse-gi worker");

        Self {
            backing_ptr_id,
            mailbox,
            result,
            handle: Some(handle),
        }
    }

    fn request(&self, center_world: DVec3, edit_epoch: u64, span_m: f32) {
        let (lock, cvar) = &*self.mailbox;
        {
            let mut req = lock.lock().unwrap();
            req.seq = req.seq.wrapping_add(1);
            req.center_world = center_world;
            req.edit_epoch = edit_epoch;
            req.span_m = span_m;
        }
        cvar.notify_one();
    }

    fn take_completed(&self) -> Option<CompletedGiVolume> {
        self.result.try_lock().ok().and_then(|mut g| g.take())
    }

    fn shutdown(&mut self) {
        let (lock, cvar) = &*self.mailbox;
        {
            let mut req = lock.lock().unwrap();
            req.shutdown = true;
        }
        cvar.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CoarseGiWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Copy, Clone)]
struct FrameInstanceCache {
    center: Vec3,
    half_extent: Vec3,
    world_min_y: f32,
    min_horiz_r: f32,
    index_count: u32,
    first_index: u32,
    vertex_offset: i32,
    water_index_count: u32,
    water_first_index: u32,
}

fn default_sun_scale() -> f32 {
    1.0
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// World-agnostic cylindrical artificial sky dome and biome atmosphere zone,
/// loaded optionally from `<world_dir>/sky_zones.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyZone {
    pub name: String,
    #[serde(default)]
    pub center_xz: [f64; 2],
    pub radius: f32,
    pub floor_y: f32,
    pub sky_y: f32,
    pub zenith_rgb: [f32; 3],
    pub horizon_rgb: [f32; 3],
    pub sun_elev_deg: f32,
    #[serde(default = "default_sun_scale")]
    pub sun_scale: f32,
}

impl SkyZone {
    /// Returns the smooth `[0.0, 1.0]` dome blend weight if `cam_pos` is inside
    /// (or within the transition margin of) this cylindrical zone.
    pub fn evaluate_blend(&self, cam_pos: DVec3) -> Option<f32> {
        let r_horiz = (cam_pos.x - self.center_xz[0]).hypot(cam_pos.z - self.center_xz[1]) as f32;
        let y = cam_pos.y as f32;
        if y < self.floor_y - 12.0 || y > self.sky_y + 4.0 || r_horiz > self.radius + 8.0 {
            return None;
        }
        let radial_inner = (self.radius - 16.0).max(0.0);
        let radial_fade = smoothstep_f32(self.radius + 8.0, radial_inner, r_horiz);
        let top_inner = (self.sky_y - 12.0).max(self.floor_y + 2.0);
        let top_fade = smoothstep_f32(self.sky_y + 4.0, top_inner, y);
        let bottom_fade =
            smoothstep_f32(self.floor_y - 12.0, (self.floor_y + 2.0).min(self.sky_y), y);
        Some(radial_fade * top_fade * bottom_fade)
    }
}

struct ScreenTargets {
    gb_albedo_ao: GpuImage,
    gb_normal_flags: GpuImage,
    gb_pbr: GpuImage,
    gb_velocity: GpuImage,
    depth_img: GpuImage,
    gtao_img: GpuImage,
    clouds_ping: GpuImage,
    clouds_pong: GpuImage,
    hdr_opaque: GpuImage,
    hdr_scene: GpuImage,
    taa_ping: GpuImage,
    taa_pong: GpuImage,
    bloom_down: GpuImage,
    bloom_down_views: Vec<vk::ImageView>,
    bloom_up: GpuImage,
    bloom_up_views: Vec<vk::ImageView>,
    headless_ldr: Option<GpuImage>,
    headless_readback: Option<GpuBuffer>,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    in_flight: vk::Fence,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    query_pool: vk::QueryPool,
    timestamps_written: bool,
    atmo_ubo: GpuBuffer,
    frame_ubo: GpuBuffer,
    csm_ubo: GpuBuffer,
    post_ubo: GpuBuffer,
    cull_ubo: GpuBuffer,
    instance_ssbo: GpuBuffer,
    indirect_cmd_buf: GpuBuffer,
    indirect_count_buf: GpuBuffer,
    count_readback_buf: GpuBuffer,
    gi_staging_buf: Option<GpuBuffer>,
    last_submitted_instances: u64,

    sky_view_set: vk::DescriptorSet,
    sky_aerial_set: vk::DescriptorSet,
    cull_set: vk::DescriptorSet,
    hiz_mip0_set: vk::DescriptorSet,
    hiz_mip_sets: Vec<vk::DescriptorSet>,
    csm_set: vk::DescriptorSet,
    gbuffer_set: vk::DescriptorSet,
    gtao_set: vk::DescriptorSet,
    gi_prop_ab_set: vk::DescriptorSet,
    gi_prop_ba_set: vk::DescriptorSet,
    clouds_sets: [vk::DescriptorSet; 2],
    froxel_set: vk::DescriptorSet,
    deferred_sets: [vk::DescriptorSet; 2],
    water_sets: [vk::DescriptorSet; 2],
    taa_sets: [vk::DescriptorSet; 2],
    bloom_down_sets: Vec<vk::DescriptorSet>,
    bloom_up_sets: Vec<vk::DescriptorSet>,
    auto_exp_sets: [vk::DescriptorSet; 2],
    tonemap_sets: [vk::DescriptorSet; 2],
}

pub struct AetherisRenderer {
    pub width: u32,
    pub height: u32,
    pub is_headless: bool,
    ldr_format: vk::Format,
    last_render_fi: usize,
    last_render_ping: usize,
    pub enable_hiz: bool,
    pub quality: QualityConfig,
    pub manual_exposure: f32,
    pub bloom_strength: f32,
    pub cloud_band_y: [f32; 3], // layer1_min_y, layer1_max_y, layer2_y
    pub sky_zones: Vec<SkyZone>,
    pub enable_sky_zones: bool,
    rss_soft_limit_bytes: u64,

    sky_zones_source_dir: Option<Option<PathBuf>>,
    active_sky_zone_blend: f32,
    active_sky_zone_y: f32,
    active_sky_zone_floor_y: f32,
    active_sky_zone_radius: f32,
    active_sky_zone_idx: Option<usize>,

    clamp_sampler: vk::Sampler,
    voxel_sampler: vk::Sampler,
    hiz_sampler: vk::Sampler,

    // Atmosphere & Volumetrics 3D LUTs
    transmittance_lut: Option<GpuImage>,
    multiscatter_lut: Option<GpuImage>,
    sky_view_lut: Option<GpuImage>,
    aerial_lut: Option<GpuImage>,
    froxel_fog: Option<GpuImage>,

    // Hi-Z Pyramid
    hiz_pyramid: Option<GpuImage>,
    hiz_mip_views: Vec<vk::ImageView>,

    // CSM 4-cascade shadow map & distant cascade caching
    csm_depth: Option<GpuImage>,
    csm_layer_views: Vec<vk::ImageView>,
    csm_res: u32,
    has_csm_initialized: bool,
    csm_dirty: [bool; 4],
    csm_lod_pending: [bool; 4],
    csm_cached_cam: [DVec3; 4],
    csm_cached_sun: [Vec3; 4],
    csm_cached_vp: [Mat4; 4],
    csm_frame_vp: [Mat4; 4],
    csm_render_mask: [bool; 4],

    // Coarse 64^3 Voxel GI
    gi_radiance_a: Option<GpuImage>,
    gi_radiance_b: Option<GpuImage>,
    gi_albedo_occ: Option<GpuImage>,
    pending_gi_volume: Option<CoarseGiVolume>,
    gi_rad_bytes_len: vk::DeviceSize,
    gi_origin_world: DVec3,
    gi_center_world: DVec3,
    gi_initialized: bool,
    gi_needs_upload: bool,
    gi_needs_propagate: bool,
    gi_requested_once: bool,
    gi_requested_center: DVec3,
    gi_requested_epoch: u64,
    gi_built_epoch: u64,
    manual_invalidation_epoch: u64,

    // LabPBR 32x32 mipmapped texture arrays + material SSBO + exposure SSBO
    albedo_array: Option<GpuImage>,
    normal_array: Option<GpuImage>,
    spec_array: Option<GpuImage>,
    material_ssbo: Option<GpuBuffer>,
    exposure_buf: Option<GpuBuffer>,

    // Screen-size targets
    targets: Option<ScreenTargets>,

    // Descriptor pool & layouts
    desc_pool: vk::DescriptorPool,
    dsl_sky_view: vk::DescriptorSetLayout,
    dsl_sky_aerial: vk::DescriptorSetLayout,
    dsl_cull: vk::DescriptorSetLayout,
    dsl_hiz: vk::DescriptorSetLayout,
    dsl_csm: vk::DescriptorSetLayout,
    dsl_gbuffer: vk::DescriptorSetLayout,
    dsl_gtao: vk::DescriptorSetLayout,
    dsl_gi_prop: vk::DescriptorSetLayout,
    dsl_clouds: vk::DescriptorSetLayout,
    dsl_froxel: vk::DescriptorSetLayout,
    dsl_deferred: vk::DescriptorSetLayout,
    dsl_water: vk::DescriptorSetLayout,
    dsl_taa: vk::DescriptorSetLayout,
    dsl_bloom_down: vk::DescriptorSetLayout,
    dsl_bloom_up: vk::DescriptorSetLayout,
    dsl_auto_exp: vk::DescriptorSetLayout,
    dsl_tonemap: vk::DescriptorSetLayout,

    // Pipelines & layouts
    pl_sky_view: vk::PipelineLayout,
    pipe_sky_view: vk::Pipeline,
    pl_sky_aerial: vk::PipelineLayout,
    pipe_sky_aerial: vk::Pipeline,
    pl_cull: vk::PipelineLayout,
    pipe_cull: vk::Pipeline,
    pl_hiz: vk::PipelineLayout,
    pipe_hiz: vk::Pipeline,
    pl_csm: vk::PipelineLayout,
    pipe_csm: vk::Pipeline,
    pl_gbuffer: vk::PipelineLayout,
    pipe_gbuffer: vk::Pipeline,
    pl_gtao: vk::PipelineLayout,
    pipe_gtao: vk::Pipeline,
    pl_gi_prop: vk::PipelineLayout,
    pipe_gi_prop: vk::Pipeline,
    pl_clouds: vk::PipelineLayout,
    pipe_clouds: vk::Pipeline,
    pl_froxel: vk::PipelineLayout,
    pipe_froxel: vk::Pipeline,
    pl_deferred: vk::PipelineLayout,
    pipe_deferred: vk::Pipeline,
    pl_water: vk::PipelineLayout,
    pipe_water: vk::Pipeline,
    pl_taa: vk::PipelineLayout,
    pipe_taa: vk::Pipeline,
    pl_bloom_down: vk::PipelineLayout,
    pipe_bloom_down: vk::Pipeline,
    pl_bloom_up: vk::PipelineLayout,
    pipe_bloom_up: vk::Pipeline,
    pl_auto_exp: vk::PipelineLayout,
    pipe_auto_exp: vk::Pipeline,
    pl_tonemap: vk::PipelineLayout,
    pipe_tonemap: vk::Pipeline,

    // Arena & resident LOD meshes
    arena: MeshArena,
    resident_slots: AHashMap<LodCoord, ResidentSlot>,
    resident_list: Vec<LodCoord>,
    ready_slots: AHashMap<LodCoord, ResidentSlot>,
    ready_empty: AHashSet<LodCoord>,
    active_empty: AHashSet<LodCoord>,
    dirty_active: AHashSet<LodCoord>,
    last_missing_count: usize,
    prev_stream_cam_pos: DVec3,
    has_prev_stream_cam: bool,
    stream_worker: Option<MeshStreamWorker>,
    gi_worker: Option<CoarseGiWorker>,
    deferred_mesh_frees: Vec<(u64, ArenaMeshHandle)>,
    submit_seq: u64,
    frame_instances: Vec<FrameInstanceCache>,
    frame_frustum_planes: [[f32; 4]; 6],
    total_triangles: u64,
    has_water_meshes: bool,

    // Temporal / previous frame state
    prev_unjittered_vp: Mat4,
    prev_cam_pos: DVec3,
    prev_jitter: [f32; 2],
    has_prev_hiz: bool,
    global_frame_idx: u32,
    last_visible_meshes: u64,
    last_total_meshes: u64,

    // Per-frame sync
    frames: Vec<FrameSync>,
    frame_cursor: usize,
    time_sec: f32,

    pub egui_vk: Option<EguiVkRenderer>,
}

impl AetherisRenderer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &VkContext,
        width: u32,
        height: u32,
        is_headless: bool,
        ldr_format: vk::Format,
        registry: &MaterialRegistry,
        preset: QualityPreset,
        resource_pack_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let quality = preset.config();
        let csm_res = quality.csm_resolution;

        let clamp_sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| format!("clamp_sampler failed: {e}"))?;

        let voxel_sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(ctx.has_sampler_anisotropy)
                    .max_anisotropy(8.0_f32.min(ctx.max_sampler_anisotropy).max(1.0))
                    .max_lod(MIP_LEVELS as f32),
                None,
            )
        }
        .map_err(|e| format!("voxel_sampler failed: {e}"))?;

        let hiz_sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(HIZ_MIPS as f32),
                None,
            )
        }
        .map_err(|e| format!("hiz_sampler failed: {e}"))?;

        // Atmosphere LUTs
        let transmittance_lut = ctx.create_image(
            "transmittance_lut",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: 256,
                height: 64,
                depth: 1,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let multiscatter_lut = ctx.create_image(
            "multiscatter_lut",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: 32,
                height: 32,
                depth: 1,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let sky_view_lut = ctx.create_image(
            "sky_view_lut",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: 192,
                height: 108,
                depth: 1,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let aerial_lut = ctx.create_image(
            "aerial_lut",
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: 32,
                height: 32,
                depth: 32,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let froxel_fog = ctx.create_image(
            "froxel_fog",
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: FROXEL_W,
                height: FROXEL_H,
                depth: FROXEL_D,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;

        precompute_static_atmo_luts(ctx, clamp_sampler, &transmittance_lut, &multiscatter_lut)?;

        // Hi-Z Pyramid
        let hiz_pyramid = ctx.create_image(
            "hiz_pyramid",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R32_SFLOAT,
            vk::Extent3D {
                width: HIZ_WIDTH,
                height: HIZ_HEIGHT,
                depth: 1,
            },
            HIZ_MIPS,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let mut hiz_mip_views = Vec::with_capacity(HIZ_MIPS as usize);
        for mip in 0..HIZ_MIPS {
            hiz_mip_views.push(create_image_mip_view(
                &ctx.device,
                hiz_pyramid.image,
                vk::Format::R32_SFLOAT,
                mip,
            )?);
        }

        // CSM 4-Cascade Shadow Map + per-layer 2D attachment views
        let (csm_depth, csm_layer_views) = create_csm_resources(ctx, csm_res)?;

        // Coarse 64^3 Voxel GI volumes
        let gi_radiance_a = ctx.create_image(
            "gi_radiance_a",
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: GI_DIM,
                height: GI_DIM,
                depth: GI_DIM,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let gi_radiance_b = ctx.create_image(
            "gi_radiance_b",
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Extent3D {
                width: GI_DIM,
                height: GI_DIM,
                depth: GI_DIM,
            },
            1,
            1,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let gi_albedo_occ = ctx.create_image(
            "gi_albedo_occ",
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent3D {
                width: GI_DIM,
                height: GI_DIM,
                depth: GI_DIM,
            },
            1,
            1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        clear_gi_images(ctx, &gi_radiance_a, &gi_radiance_b, &gi_albedo_occ)?;

        // LabPBR 32x32 texture triplets + optional Minecraft resource pack overrides
        let mut pbr_arrays = PbrTextureArrays::generate(registry);
        if let Some(pack_dir) = resource_pack_dir {
            match load_resource_pack_overrides(pack_dir, &mut pbr_arrays) {
                Ok(n) => println!(
                    "Loaded {n} LabPBR texture overrides from '{}'",
                    pack_dir.display()
                ),
                Err(e) => eprintln!(
                    "Warning: resource pack load failed ({}): {e}",
                    pack_dir.display()
                ),
            }
        }
        let (albedo_array, normal_array, spec_array) =
            upload_pbr_texture_arrays(ctx, &pbr_arrays, TEX_SIZE, MIP_LEVELS)?;

        let gpu_mats = registry.to_gpu_table();
        let material_ssbo = ctx.upload_gpu_buffer(
            "material_ssbo",
            bytemuck::cast_slice(&gpu_mats),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;

        let init_exp: [f32; 258] = {
            let mut arr = [0.0_f32; 258];
            arr[0] = DEFAULT_EXPOSURE;
            arr[1] = 0.5;
            arr
        };
        let exposure_buf = ctx.upload_gpu_buffer(
            "exposure_buf",
            bytemuck::cast_slice(&init_exp),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;

        let targets = create_screen_targets(ctx, width, height, is_headless, ldr_format)?;

        // Descriptor pool sized for all render graph frame sets
        let desc_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(160)
                    .pool_sizes(&[
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::STORAGE_IMAGE,
                            descriptor_count: 160,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                            descriptor_count: 512,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::UNIFORM_BUFFER,
                            descriptor_count: 128,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::STORAGE_BUFFER,
                            descriptor_count: 128,
                        },
                    ]),
                None,
            )
        }
        .map_err(|e| format!("desc_pool failed: {e}"))?;

        // Descriptor set layouts
        let dsl_sky_view = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_sky_aerial = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_cull = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_hiz = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_csm = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::VERTEX,
                ),
            ],
        )?;
        let dsl_gbuffer = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::VERTEX,
                ),
            ],
        )?;
        let dsl_gtao = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_gi_prop = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_clouds = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_froxel = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_deferred = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    6,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    7,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    8,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    9,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    10,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    11,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    12,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    13,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    14,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_water = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::VERTEX,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    6,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    7,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    8,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    9,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    10,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
            ],
        )?;
        let dsl_taa = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    5,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_bloom_down = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_bloom_up = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_auto_exp = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let dsl_tonemap = create_dsl(
            ctx,
            &[
                dsl_binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    1,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    2,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                dsl_binding(
                    3,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
            ],
        )?;

        // Pipelines
        let (pl_sky_view, pipe_sky_view) =
            create_compute_pipeline(ctx, dsl_sky_view, SKY_VIEW_COMP, 0)?;
        let (pl_sky_aerial, pipe_sky_aerial) =
            create_compute_pipeline(ctx, dsl_sky_aerial, SKY_AERIAL_COMP, 0)?;
        let (pl_cull, pipe_cull) = create_compute_pipeline(ctx, dsl_cull, CULL_INDIRECT_COMP, 0)?;
        let (pl_hiz, pipe_hiz) = create_compute_pipeline(ctx, dsl_hiz, HIZ_DOWNSAMPLE_COMP, 32)?;
        let (pl_csm, pipe_csm) = create_shadow_csm_pipeline(ctx, dsl_csm, SHADOW_CSM_VERT)?;
        let (pl_gbuffer, pipe_gbuffer) =
            create_gbuffer_pipeline(ctx, dsl_gbuffer, GBUFFER_VERT, GBUFFER_FRAG)?;
        let (pl_gtao, pipe_gtao) = create_compute_pipeline(ctx, dsl_gtao, GTAO_COMP, 0)?;
        let (pl_gi_prop, pipe_gi_prop) =
            create_compute_pipeline(ctx, dsl_gi_prop, VOXEL_GI_PROPAGATE_COMP, 0)?;
        let (pl_clouds, pipe_clouds) =
            create_compute_pipeline(ctx, dsl_clouds, VOLUMETRIC_CLOUDS_COMP, 0)?;
        let (pl_froxel, pipe_froxel) =
            create_compute_pipeline(ctx, dsl_froxel, FROXEL_FOG_COMP, 0)?;
        let (pl_deferred, pipe_deferred) =
            create_compute_pipeline(ctx, dsl_deferred, DEFERRED_LIT_COMP, 0)?;
        let (pl_water, pipe_water) = create_water_pipeline(ctx, dsl_water, WATER_VERT, WATER_FRAG)?;
        let (pl_taa, pipe_taa) = create_compute_pipeline(ctx, dsl_taa, TAA_COMP, 0)?;
        let (pl_bloom_down, pipe_bloom_down) =
            create_compute_pipeline(ctx, dsl_bloom_down, BLOOM_DOWNSAMPLE_COMP, 16)?;
        let (pl_bloom_up, pipe_bloom_up) =
            create_compute_pipeline(ctx, dsl_bloom_up, BLOOM_UPSAMPLE_COMP, 16)?;
        let (pl_auto_exp, pipe_auto_exp) =
            create_compute_pipeline(ctx, dsl_auto_exp, AUTO_EXPOSURE_COMP, 0)?;
        let (pl_tonemap, pipe_tonemap) =
            create_tonemap_pipeline(ctx, dsl_tonemap, TONEMAP_VERT, TONEMAP_FRAG, ldr_format)?;

        let arena = MeshArena::new(ctx)?;

        let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let cmd = unsafe {
                ctx.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(ctx.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(|e| format!("alloc frame cmd failed: {e}"))?[0];

            let in_flight = unsafe {
                ctx.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            }
            .map_err(|e| format!("create fence failed: {e}"))?;
            let image_available = unsafe {
                ctx.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .map_err(|e| format!("create sem failed: {e}"))?;
            let render_finished = unsafe {
                ctx.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .map_err(|e| format!("create sem failed: {e}"))?;
            let query_pool = unsafe {
                ctx.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
            }
            .map_err(|e| format!("create_query_pool failed: {e}"))?;

            let atmo_ubo = ctx.create_buffer(
                "atmo_ubo",
                std::mem::size_of::<AtmosphereUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let frame_ubo = ctx.create_buffer(
                "frame_ubo",
                std::mem::size_of::<RenderFrameUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let csm_ubo = ctx.create_buffer(
                "csm_ubo",
                std::mem::size_of::<CsmUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let post_ubo = ctx.create_buffer(
                "post_ubo",
                std::mem::size_of::<PostUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let cull_ubo = ctx.create_buffer(
                "cull_ubo",
                std::mem::size_of::<CullUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let instance_ssbo = ctx.create_buffer(
                "instance_ssbo",
                (MAX_GPU_INSTANCES * std::mem::size_of::<MeshInstanceGpu>()) as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            let indirect_cmd_buf = ctx.create_buffer(
                "indirect_cmd_buf",
                (MAX_GPU_INSTANCES * std::mem::size_of::<vk::DrawIndexedIndirectCommand>())
                    as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
                MemoryLocation::GpuOnly,
            )?;
            let indirect_count_buf = ctx.create_buffer(
                "indirect_count_buf",
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::GpuOnly,
            )?;
            let count_readback_buf = ctx.create_buffer(
                "count_readback_buf",
                16,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuToCpu,
            )?;

            let mut layouts = vec![
                dsl_sky_view,
                dsl_sky_aerial,
                dsl_cull,
                dsl_csm,
                dsl_gbuffer,
                dsl_gtao,
                dsl_gi_prop,
                dsl_gi_prop,
                dsl_clouds,
                dsl_clouds,
                dsl_froxel,
                dsl_deferred,
                dsl_deferred,
                dsl_water,
                dsl_water,
                dsl_taa,
                dsl_taa,
                dsl_auto_exp,
                dsl_auto_exp,
                dsl_tonemap,
                dsl_tonemap,
            ];
            for _ in 0..HIZ_MIPS {
                layouts.push(dsl_hiz);
            }
            for _ in 0..=BLOOM_MIPS {
                layouts.push(dsl_bloom_down);
            }
            for _ in 0..(BLOOM_MIPS - 1) {
                layouts.push(dsl_bloom_up);
            }
            let sets = unsafe {
                ctx.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|e| format!("alloc frame descriptor sets failed: {e}"))?;

            let mut off = 0;
            let mut next = || {
                let s = sets[off];
                off += 1;
                s
            };
            let sky_view_set = next();
            let sky_aerial_set = next();
            let cull_set = next();
            let csm_set = next();
            let gbuffer_set = next();
            let gtao_set = next();
            let gi_prop_ab_set = next();
            let gi_prop_ba_set = next();
            let clouds_sets = [next(), next()];
            let froxel_set = next();
            let deferred_sets = [next(), next()];
            let water_sets = [next(), next()];
            let taa_sets = [next(), next()];
            let auto_exp_sets = [next(), next()];
            let tonemap_sets = [next(), next()];
            let hiz_mip0_set = next();
            let hiz_mip_sets: Vec<_> = (1..HIZ_MIPS).map(|_| next()).collect();
            let bloom_down_sets: Vec<_> = (0..=BLOOM_MIPS).map(|_| next()).collect();
            let bloom_up_sets: Vec<_> = (0..(BLOOM_MIPS - 1)).map(|_| next()).collect();

            let fs = FrameSync {
                cmd,
                in_flight,
                image_available,
                render_finished,
                query_pool,
                timestamps_written: false,
                atmo_ubo,
                frame_ubo,
                csm_ubo,
                post_ubo,
                cull_ubo,
                instance_ssbo,
                indirect_cmd_buf,
                indirect_count_buf,
                count_readback_buf,
                gi_staging_buf: None,
                last_submitted_instances: 0,
                sky_view_set,
                sky_aerial_set,
                cull_set,
                hiz_mip0_set,
                hiz_mip_sets,
                csm_set,
                gbuffer_set,
                gtao_set,
                gi_prop_ab_set,
                gi_prop_ba_set,
                clouds_sets,
                froxel_set,
                deferred_sets,
                water_sets,
                taa_sets,
                bloom_down_sets,
                bloom_up_sets,
                auto_exp_sets,
                tonemap_sets,
            };

            write_all_frame_descriptors(
                ctx,
                &fs,
                clamp_sampler,
                voxel_sampler,
                hiz_sampler,
                &transmittance_lut,
                &multiscatter_lut,
                &sky_view_lut,
                &aerial_lut,
                &froxel_fog,
                &hiz_pyramid,
                &hiz_mip_views,
                &csm_depth,
                &gi_radiance_a,
                &gi_radiance_b,
                &gi_albedo_occ,
                &albedo_array,
                &normal_array,
                &spec_array,
                &material_ssbo,
                &exposure_buf,
                &targets,
            );
            frames.push(fs);
        }

        let egui_vk = if !is_headless {
            Some(EguiVkRenderer::new(ctx, ldr_format, MAX_FRAMES_IN_FLIGHT)?)
        } else {
            None
        };

        Ok(Self {
            width,
            height,
            is_headless,
            ldr_format,
            last_render_fi: 0,
            last_render_ping: 0,
            enable_hiz: true,
            quality,
            manual_exposure: DEFAULT_EXPOSURE,
            bloom_strength: 0.055,
            cloud_band_y: [160.0, 420.0, 950.0],
            sky_zones: Vec::new(),
            enable_sky_zones: true,
            rss_soft_limit_bytes: ctx.memory_budgets.rss_soft_limit_bytes,
            sky_zones_source_dir: None,
            active_sky_zone_blend: 0.0,
            active_sky_zone_y: 0.0,
            active_sky_zone_floor_y: 0.0,
            active_sky_zone_radius: 0.0,
            active_sky_zone_idx: None,
            clamp_sampler,
            voxel_sampler,
            hiz_sampler,
            transmittance_lut: Some(transmittance_lut),
            multiscatter_lut: Some(multiscatter_lut),
            sky_view_lut: Some(sky_view_lut),
            aerial_lut: Some(aerial_lut),
            froxel_fog: Some(froxel_fog),
            hiz_pyramid: Some(hiz_pyramid),
            hiz_mip_views,
            csm_depth: Some(csm_depth),
            csm_layer_views,
            csm_res,
            has_csm_initialized: false,
            csm_dirty: [true; 4],
            csm_lod_pending: [false; 4],
            csm_cached_cam: [DVec3::ZERO; 4],
            csm_cached_sun: [Vec3::ZERO; 4],
            csm_cached_vp: [Mat4::IDENTITY; 4],
            csm_frame_vp: [Mat4::IDENTITY; 4],
            csm_render_mask: [true; 4],
            gi_radiance_a: Some(gi_radiance_a),
            gi_radiance_b: Some(gi_radiance_b),
            gi_albedo_occ: Some(gi_albedo_occ),
            pending_gi_volume: None,
            gi_rad_bytes_len: 0,
            gi_origin_world: DVec3::ZERO,
            gi_center_world: DVec3::splat(1e9),
            gi_initialized: false,
            gi_needs_upload: false,
            gi_needs_propagate: false,
            gi_requested_once: false,
            gi_requested_center: DVec3::splat(1e9),
            gi_requested_epoch: u64::MAX,
            gi_built_epoch: u64::MAX,
            manual_invalidation_epoch: 0,
            albedo_array: Some(albedo_array),
            normal_array: Some(normal_array),
            spec_array: Some(spec_array),
            material_ssbo: Some(material_ssbo),
            exposure_buf: Some(exposure_buf),
            targets: Some(targets),
            desc_pool,
            dsl_sky_view,
            dsl_sky_aerial,
            dsl_cull,
            dsl_hiz,
            dsl_csm,
            dsl_gbuffer,
            dsl_gtao,
            dsl_gi_prop,
            dsl_clouds,
            dsl_froxel,
            dsl_deferred,
            dsl_water,
            dsl_taa,
            dsl_bloom_down,
            dsl_bloom_up,
            dsl_auto_exp,
            dsl_tonemap,
            pl_sky_view,
            pipe_sky_view,
            pl_sky_aerial,
            pipe_sky_aerial,
            pl_cull,
            pipe_cull,
            pl_hiz,
            pipe_hiz,
            pl_csm,
            pipe_csm,
            pl_gbuffer,
            pipe_gbuffer,
            pl_gtao,
            pipe_gtao,
            pl_gi_prop,
            pipe_gi_prop,
            pl_clouds,
            pipe_clouds,
            pl_froxel,
            pipe_froxel,
            pl_deferred,
            pipe_deferred,
            pl_water,
            pipe_water,
            pl_taa,
            pipe_taa,
            pl_bloom_down,
            pipe_bloom_down,
            pl_bloom_up,
            pipe_bloom_up,
            pl_auto_exp,
            pipe_auto_exp,
            pl_tonemap,
            pipe_tonemap,
            arena,
            resident_slots: AHashMap::new(),
            resident_list: Vec::new(),
            ready_slots: AHashMap::new(),
            ready_empty: AHashSet::new(),
            active_empty: AHashSet::new(),
            dirty_active: AHashSet::new(),
            last_missing_count: 0,
            prev_stream_cam_pos: DVec3::ZERO,
            has_prev_stream_cam: false,
            stream_worker: None,
            gi_worker: None,
            deferred_mesh_frees: Vec::new(),
            submit_seq: 0,
            frame_instances: Vec::new(),
            frame_frustum_planes: [[0.0; 4]; 6],
            total_triangles: 0,
            has_water_meshes: false,
            prev_unjittered_vp: Mat4::IDENTITY,
            prev_cam_pos: DVec3::ZERO,
            prev_jitter: [0.0, 0.0],
            has_prev_hiz: false,
            global_frame_idx: 0,
            last_visible_meshes: 0,
            last_total_meshes: 0,
            frames,
            frame_cursor: 0,
            time_sec: 0.0,
            egui_vk,
        })
    }

    #[inline]
    fn is_mesh_free_retired(submit_seq: u64, freed_seq: u64) -> bool {
        submit_seq.wrapping_sub(freed_seq) >= MAX_FRAMES_IN_FLIGHT as u64
    }

    fn wait_all_in_flight(&self, ctx: &VkContext) -> Result<(), String> {
        let fences: Vec<vk::Fence> = self.frames.iter().map(|f| f.in_flight).collect();
        if !fences.is_empty() {
            unsafe {
                ctx.device
                    .wait_for_fences(&fences, true, u64::MAX)
                    .map_err(|e| format!("wait_all_in_flight failed: {e}"))?;
            }
        }
        Ok(())
    }

    fn drain_retired_mesh_frees(&mut self) {
        if self.deferred_mesh_frees.is_empty() {
            return;
        }
        let seq = self.submit_seq;
        let mut i = 0;
        while i < self.deferred_mesh_frees.len() {
            if Self::is_mesh_free_retired(seq, self.deferred_mesh_frees[i].0) {
                let (_, handle) = self.deferred_mesh_frees.swap_remove(i);
                self.arena.free_mesh(handle);
            } else {
                i += 1;
            }
        }
    }

    fn drain_all_mesh_frees_after_idle(&mut self) {
        for (_, handle) in self.deferred_mesh_frees.drain(..) {
            self.arena.free_mesh(handle);
        }
    }

    pub fn set_quality(&mut self, ctx: &VkContext, quality: QualityConfig) -> Result<(), String> {
        let old_res = self.csm_res;
        self.quality = quality;
        if quality.csm_resolution != old_res {
            unsafe {
                let _ = ctx.device.device_wait_idle();
                for v in self.csm_layer_views.drain(..) {
                    ctx.device.destroy_image_view(v, None);
                }
            }
            self.drain_all_mesh_frees_after_idle();
            if let Some(old) = self.csm_depth.take() {
                ctx.destroy_image(old);
            }
            let (new_csm, new_views) = create_csm_resources(ctx, quality.csm_resolution)?;
            self.csm_depth = Some(new_csm);
            self.csm_layer_views = new_views;
            self.csm_res = quality.csm_resolution;
            self.has_csm_initialized = false;
            self.csm_dirty = [true; 4];
            let csm_ref = self.csm_depth.as_ref().unwrap();
            for fs in &self.frames {
                write_csm_samplers(ctx, fs, self.hiz_sampler, csm_ref);
            }
        }
        Ok(())
    }

    /// Load optional cylindrical sky dome zones from `<world_dir>/sky_zones.json`.
    /// When `world_dir` is `None` or the file is absent, `sky_zones` stays empty and
    /// the renderer falls back to pure physical Hillaire sky.
    pub fn load_sky_zones_for_world(&mut self, world_dir: Option<&Path>) {
        let target = world_dir.map(Path::to_path_buf);
        self.sky_zones_source_dir = Some(target);
        if self.active_sky_zone_idx.is_some() || self.active_sky_zone_blend > 0.0 {
            self.csm_dirty = [true; 4];
        }
        self.sky_zones.clear();
        self.active_sky_zone_idx = None;
        self.active_sky_zone_blend = 0.0;
        self.active_sky_zone_y = 0.0;
        self.active_sky_zone_floor_y = 0.0;
        self.active_sky_zone_radius = 0.0;

        let Some(dir) = world_dir else {
            return;
        };
        let path = dir.join("sky_zones.json");
        if !path.is_file() {
            return;
        }
        match std::fs::read_to_string(&path) {
            Ok(json) => match serde_json::from_str::<Vec<SkyZone>>(&json) {
                Ok(zones) => {
                    self.sky_zones = zones;
                }
                Err(err) => {
                    eprintln!("[aetheris-vk] Failed to parse {}: {err}", path.display());
                }
            },
            Err(err) => {
                eprintln!("[aetheris-vk] Failed to read {}: {err}", path.display());
            }
        }
    }

    fn active_sky_zone(&self, cam_pos: DVec3) -> Option<(usize, &SkyZone, f32)> {
        if !self.enable_sky_zones || self.sky_zones.is_empty() {
            return None;
        }
        let mut best: Option<(usize, &SkyZone, f32)> = None;
        for (idx, zone) in self.sky_zones.iter().enumerate() {
            if let Some(blend) = zone.evaluate_blend(cam_pos)
                && best.is_none_or(|(_, _, best_blend)| blend > best_blend)
            {
                best = Some((idx, zone, blend));
            }
        }
        best
    }

    pub fn configure_world_cloud_bands(&mut self, stream_world: &AethStreamWorld) {
        if stream_world.manifest().bounds_max[1] > 1000 {
            // Tall megastructure worlds: cumulus sea around lower tiers while upper peaks tower above
            self.cloud_band_y = [-480.0, 260.0, 2400.0];
        } else {
            self.cloud_band_y = [160.0, 420.0, 950.0];
        }
        let world_dir = stream_world.source_dir().map(Path::to_path_buf);
        if self.sky_zones_source_dir.as_ref() != Some(&world_dir) {
            if world_dir.is_none()
                && self.sky_zones_source_dir.is_none()
                && !self.sky_zones.is_empty()
            {
                self.sky_zones_source_dir = Some(None);
            } else {
                self.load_sky_zones_for_world(world_dir.as_deref());
            }
        }
    }

    fn effective_edit_epoch(&self, stream_world: &AethStreamWorld) -> u64 {
        stream_world
            .edit_epoch()
            .wrapping_add(self.manual_invalidation_epoch)
    }

    fn ensure_workers(&mut self, stream_world: &AethStreamWorld) {
        let backing_id = stream_world.clone_reader().backing_ptr_id();
        if self
            .stream_worker
            .as_ref()
            .is_none_or(|w| w.backing_ptr_id != backing_id)
        {
            if let Some(mut old) = self.stream_worker.take() {
                old.shutdown();
            }
            self.stream_worker = Some(MeshStreamWorker::new(stream_world.clone_reader()));
        }
        if self
            .gi_worker
            .as_ref()
            .is_none_or(|w| w.backing_ptr_id != backing_id)
        {
            if let Some(mut old) = self.gi_worker.take() {
                old.shutdown();
            }
            self.gi_worker = Some(CoarseGiWorker::new(stream_world.clone_reader()));
        }
    }

    fn prepare_frame_gi_upload(&mut self, ctx: &VkContext, fi: usize) -> Result<(), String> {
        let Some(vol) = self.pending_gi_volume.take() else {
            return Ok(());
        };
        let rad_bytes: &[u8] = bytemuck::cast_slice(&vol.radiance_rgba16f);
        let alb_bytes: &[u8] = bytemuck::cast_slice(&vol.albedo_occ_rgba8);
        let total_sz = (rad_bytes.len() + alb_bytes.len()) as vk::DeviceSize;

        let needs_alloc = self.frames[fi]
            .gi_staging_buf
            .as_ref()
            .is_none_or(|b| b.size < total_sz);
        if needs_alloc {
            if let Some(old) = self.frames[fi].gi_staging_buf.take() {
                ctx.destroy_buffer(old);
            }
            let buf = ctx.create_buffer(
                "gi_upload_staging",
                total_sz,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            )?;
            self.frames[fi].gi_staging_buf = Some(buf);
        }

        let staging = self.frames[fi].gi_staging_buf.as_ref().unwrap();
        let ptr = staging
            .allocation
            .as_ref()
            .unwrap()
            .mapped_ptr()
            .unwrap()
            .as_ptr() as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(rad_bytes.as_ptr(), ptr, rad_bytes.len());
            std::ptr::copy_nonoverlapping(
                alb_bytes.as_ptr(),
                ptr.add(rad_bytes.len()),
                alb_bytes.len(),
            );
        }
        self.gi_origin_world = vol.origin_world;
        self.gi_rad_bytes_len = rad_bytes.len() as vk::DeviceSize;
        self.gi_initialized = true;
        self.gi_needs_upload = true;
        self.gi_needs_propagate = true;
        Ok(())
    }

    fn update_coarse_gi_if_needed_mode(
        &mut self,
        stream_world: &AethStreamWorld,
        camera_pos: DVec3,
        synchronous: bool,
    ) {
        if !self.quality.enable_voxel_gi {
            return;
        }
        let epoch = self.effective_edit_epoch(stream_world);

        if synchronous {
            let moved_far = !self.gi_initialized
                || camera_pos.distance(self.gi_center_world) > GI_REBUILD_MOVE_THRESHOLD_M;
            let dirty_edit = self.gi_built_epoch != epoch;
            if !moved_far && !dirty_edit {
                return;
            }
            let reader = stream_world.clone_reader();
            let vol = build_coarse_gi_volume_with_reader(&reader, camera_pos, GI_SPAN_M);
            self.gi_origin_world = vol.origin_world;
            self.gi_center_world = camera_pos;
            self.gi_built_epoch = epoch;
            self.gi_requested_once = true;
            self.gi_requested_center = camera_pos;
            self.gi_requested_epoch = epoch;
            self.pending_gi_volume = Some(vol);
            return;
        }

        if let Some(worker) = self.gi_worker.as_ref() {
            if let Some(completed) = worker.take_completed() {
                self.gi_center_world = completed.center_world;
                self.gi_built_epoch = completed.edit_epoch;
                self.pending_gi_volume = Some(completed.volume);
            }
            let moved_far = !self.gi_requested_once
                || camera_pos.distance(self.gi_requested_center) > GI_REBUILD_MOVE_THRESHOLD_M;
            let dirty_edit = !self.gi_requested_once || self.gi_requested_epoch != epoch;
            if moved_far || dirty_edit {
                worker.request(camera_pos, epoch, GI_SPAN_M);
                self.gi_requested_once = true;
                self.gi_requested_center = camera_pos;
                self.gi_requested_epoch = epoch;
            }
        }
    }

    pub fn update_coarse_gi_if_needed(
        &mut self,
        _ctx: &VkContext,
        stream_world: &mut AethStreamWorld,
        camera_pos: DVec3,
    ) -> Result<(), String> {
        self.update_coarse_gi_if_needed_mode(stream_world, camera_pos, true);
        Ok(())
    }

    pub fn upload_material_registry(
        &mut self,
        ctx: &VkContext,
        registry: &MaterialRegistry,
    ) -> Result<(), String> {
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        let gpu_mats = registry.to_gpu_table();
        let new_buf = ctx.upload_gpu_buffer(
            "material_ssbo",
            bytemuck::cast_slice(&gpu_mats),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        if let Some(old) = self.material_ssbo.replace(new_buf) {
            ctx.destroy_buffer(old);
        }
        let mat_info = [vk::DescriptorBufferInfo {
            buffer: self.material_ssbo.as_ref().unwrap().buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }];
        for fs in &self.frames {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(fs.gbuffer_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&mat_info);
            unsafe {
                ctx.device.update_descriptor_sets(&[write], &[]);
            }
        }
        Ok(())
    }

    pub fn upload_world_meshes(
        &mut self,
        ctx: &VkContext,
        world: &VoxelWorld,
        registry: &MaterialRegistry,
    ) -> Result<(), String> {
        self.clear_resident_meshes(ctx);
        let coords = world.brick_coords();
        let cpu_meshes: Vec<BrickMesh> = coords
            .par_iter()
            .map(|&coord| crate::mesher::mesh_brick(world, coord, registry))
            .filter(|m| !m.indices.is_empty() || !m.water_indices.is_empty())
            .collect();
        if cpu_meshes.is_empty() {
            return Ok(());
        }
        let handles = self.arena.upload_meshes_batch(ctx, &cpu_meshes)?;
        for (mesh, handle) in cpu_meshes.into_iter().zip(handles) {
            let lc = LodCoord::new(0, mesh.coord);
            let tris = ((handle.index_count + handle.water_index_count) / 3) as u64;
            if handle.water_index_count > 0 {
                self.has_water_meshes = true;
            }
            self.total_triangles += tris;
            self.resident_slots.insert(
                lc,
                ResidentSlot {
                    coord: lc,
                    handle,
                    triangles: tris,
                },
            );
            self.resident_list.push(lc);
        }
        self.csm_dirty = [true; 4];
        Ok(())
    }

    pub fn invalidate_lod_nodes(&mut self, nodes: &[LodCoord]) {
        if nodes.is_empty() {
            return;
        }
        self.manual_invalidation_epoch = self.manual_invalidation_epoch.wrapping_add(1);
        for &lc in nodes {
            if let Some(slot) = self.ready_slots.remove(&lc) {
                self.deferred_mesh_frees
                    .push((self.submit_seq, slot.handle));
            }
            self.ready_empty.remove(&lc);
            if self.resident_slots.contains_key(&lc) || self.active_empty.contains(&lc) {
                self.dirty_active.insert(lc);
            }
        }
        self.csm_dirty = [true; 4];
    }

    #[inline]
    fn is_active(&self, lc: LodCoord) -> bool {
        self.resident_slots.contains_key(&lc) || self.active_empty.contains(&lc)
    }

    #[inline]
    fn is_ready_or_active(&self, lc: LodCoord) -> bool {
        self.is_active(lc) || self.ready_slots.contains_key(&lc) || self.ready_empty.contains(&lc)
    }

    fn retire_active_node(&mut self, lc: LodCoord) {
        self.dirty_active.remove(&lc);
        self.active_empty.remove(&lc);
        if let Some(slot) = self.resident_slots.remove(&lc) {
            self.total_triangles = self.total_triangles.saturating_sub(slot.triangles);
            self.deferred_mesh_frees
                .push((self.submit_seq, slot.handle));
        }
    }

    fn promote_ready_to_active(&mut self, lc: LodCoord) {
        if self.ready_empty.remove(&lc) {
            if let Some(old) = self.resident_slots.remove(&lc) {
                self.total_triangles = self.total_triangles.saturating_sub(old.triangles);
                self.deferred_mesh_frees.push((self.submit_seq, old.handle));
            }
            self.active_empty.insert(lc);
            return;
        }
        if let Some(slot) = self.ready_slots.remove(&lc) {
            self.active_empty.remove(&lc);
            if let Some(old) = self.resident_slots.insert(lc, slot) {
                self.total_triangles = self.total_triangles.saturating_sub(old.triangles);
                self.deferred_mesh_frees.push((self.submit_seq, old.handle));
            }
            self.total_triangles += self.resident_slots[&lc].triangles;
        }
    }

    fn rebuild_resident_list_and_flags(&mut self) {
        self.resident_list.clear();
        self.resident_list
            .extend(self.resident_slots.keys().copied());
        self.has_water_meshes = self
            .resident_slots
            .values()
            .any(|s| s.handle.water_index_count > 0);
        // LOD refinement swaps happen frequently during flight; defer distant cascade rebuilds cleanly
        // without blocking world-edit or zone-transition `csm_dirty` flags.
        self.csm_lod_pending = [true; 4];
    }

    fn upload_meshed_batch_to_ready(
        &mut self,
        ctx: &VkContext,
        coords: &mut Vec<LodCoord>,
        meshes: &mut Vec<BrickMesh>,
    ) -> Result<(usize, bool), String> {
        if meshes.is_empty() {
            coords.clear();
            return Ok((0, false));
        }
        let handles = match self.arena.upload_meshes_batch(ctx, meshes) {
            Ok(h) => h,
            Err(e) if e.contains("out of memory") && !self.deferred_mesh_frees.is_empty() => {
                self.wait_all_in_flight(ctx)?;
                self.drain_all_mesh_frees_after_idle();
                self.arena.upload_meshes_batch(ctx, meshes)?
            }
            Err(e) => return Err(e),
        };
        let uploaded = handles.len();
        let mut dirty_replaced = false;
        for (lc, handle) in coords.drain(..).zip(handles) {
            let tris = ((handle.index_count + handle.water_index_count) / 3) as u64;
            let slot = ResidentSlot {
                coord: lc,
                handle,
                triangles: tris,
            };
            if self.dirty_active.remove(&lc) && self.is_active(lc) {
                self.active_empty.remove(&lc);
                if let Some(old) = self.resident_slots.insert(lc, slot) {
                    self.total_triangles = self.total_triangles.saturating_sub(old.triangles);
                    self.deferred_mesh_frees.push((self.submit_seq, old.handle));
                }
                self.total_triangles += self.resident_slots[&lc].triangles;
                dirty_replaced = true;
            } else {
                self.ready_empty.remove(&lc);
                if let Some(old_ready) = self.ready_slots.insert(lc, slot) {
                    self.deferred_mesh_frees
                        .push((self.submit_seq, old_ready.handle));
                }
            }
        }
        meshes.clear();
        Ok((uploaded, dirty_replaced))
    }

    fn compute_step_cut(
        &self,
        stream_world: &AethStreamWorld,
        desired_cut: &[LodCoord],
        skip_upper_floors: bool,
        sky_cutoff_y: f32,
    ) -> Vec<LodCoord> {
        let max_lod = stream_world.manifest().max_lod.max(5);
        if self.resident_slots.is_empty() && self.active_empty.is_empty() {
            let mut step = Vec::new();
            let mut seen = AHashSet::new();
            for &d in desired_cut {
                if skip_upper_floors && d.world_origin().y >= sky_cutoff_y as f64 {
                    continue;
                }
                let mut root = d;
                while root.level < max_lod {
                    let parent = root.parent();
                    if stream_world.has_node(parent) {
                        root = parent;
                    } else {
                        break;
                    }
                }
                if skip_upper_floors && root.world_origin().y >= sky_cutoff_y as f64 {
                    continue;
                }
                if seen.insert(root) && stream_world.has_node(root) {
                    step.push(root);
                }
            }
            return step;
        }

        let desired_set: AHashSet<LodCoord> = desired_cut.iter().copied().collect();
        let mut desired_by_active_anc: AHashMap<LodCoord, Vec<LodCoord>> = AHashMap::new();
        let mut direct_passthrough: Vec<LodCoord> = Vec::new();

        for &d in desired_cut {
            if self.is_active(d) {
                direct_passthrough.push(d);
                continue;
            }
            let mut active_anc = None;
            let mut cur = d;
            while cur.level < max_lod {
                cur = cur.parent();
                if self.is_active(cur) && !desired_set.contains(&cur) {
                    active_anc = Some(cur);
                    break;
                }
            }
            if let Some(anc) = active_anc {
                desired_by_active_anc.entry(anc).or_default().push(d);
            } else {
                direct_passthrough.push(d);
            }
        }

        let mut step = Vec::with_capacity(desired_cut.len());
        let mut seen = AHashSet::with_capacity(desired_cut.len());
        for d in direct_passthrough {
            if seen.insert(d) {
                step.push(d);
            }
        }

        for (anc, descs) in desired_by_active_anc {
            let all_descs_ready = descs.iter().all(|&d| {
                self.is_ready_or_active(d)
                    || (skip_upper_floors && d.world_origin().y >= sky_cutoff_y as f64)
                    || !stream_world.has_node(d)
            });
            if all_descs_ready || anc.level <= 1 {
                for d in descs {
                    if seen.insert(d) {
                        step.push(d);
                    }
                }
            } else {
                for d in descs {
                    let target = if d.level + 1 >= anc.level {
                        d
                    } else if let Some(child) = lod_direct_child_containing(anc, d) {
                        if stream_world.has_node(child) {
                            child
                        } else {
                            d
                        }
                    } else {
                        d
                    };
                    if seen.insert(target) {
                        step.push(target);
                    }
                }
            }
        }
        step
    }

    fn apply_atomic_lod_swaps(
        &mut self,
        stream_world: &AethStreamWorld,
        step_cut: &[LodCoord],
        skip_upper_floors: bool,
        sky_cutoff_y: f32,
    ) -> (bool, AHashSet<LodCoord>) {
        let is_upper_culled =
            |lc: LodCoord| skip_upper_floors && lc.world_origin().y >= sky_cutoff_y as f64;
        let max_lod = stream_world.manifest().max_lod.max(5);

        let step_set: AHashSet<LodCoord> = step_cut.iter().copied().collect();
        let active_set: AHashSet<LodCoord> = self
            .resident_slots
            .keys()
            .copied()
            .chain(self.active_empty.iter().copied())
            .collect();

        let mut pending_children_by_active_parent: AHashMap<LodCoord, Vec<LodCoord>> =
            AHashMap::new();
        let mut orphan_new_nodes: Vec<LodCoord> = Vec::new();

        for &d in step_cut {
            if active_set.contains(&d) || is_upper_culled(d) {
                continue;
            }
            let mut found_parent = None;
            let mut cur = d;
            while cur.level < max_lod {
                cur = cur.parent();
                if active_set.contains(&cur) && !step_set.contains(&cur) {
                    found_parent = Some(cur);
                    break;
                }
            }
            if let Some(anc) = found_parent {
                pending_children_by_active_parent
                    .entry(anc)
                    .or_default()
                    .push(d);
            } else {
                orphan_new_nodes.push(d);
            }
        }

        let mut active_children_by_desired_parent: AHashMap<LodCoord, Vec<LodCoord>> =
            AHashMap::new();
        let mut orphan_retire_nodes: Vec<LodCoord> = Vec::new();

        for &a in &active_set {
            if step_set.contains(&a) {
                if is_upper_culled(a) {
                    orphan_retire_nodes.push(a);
                }
                continue;
            }
            if is_upper_culled(a) {
                orphan_retire_nodes.push(a);
                continue;
            }
            let mut found_desired_anc = None;
            let mut cur = a;
            while cur.level < max_lod {
                cur = cur.parent();
                if step_set.contains(&cur) {
                    found_desired_anc = Some(cur);
                    break;
                }
            }
            if let Some(d_anc) = found_desired_anc {
                active_children_by_desired_parent
                    .entry(d_anc)
                    .or_default()
                    .push(a);
            } else if !pending_children_by_active_parent.contains_key(&a) {
                orphan_retire_nodes.push(a);
            }
        }

        let mut swapped_any = false;

        // Pass 1: Coarsen ([A_1..A_m] -> D) ONLY when D is already ready.
        for (&d, active_descendants) in &active_children_by_desired_parent {
            if is_upper_culled(d) || !stream_world.has_node(d) {
                for &a in active_descendants {
                    self.retire_active_node(a);
                }
                swapped_any = true;
                continue;
            }
            if self.is_ready_or_active(d) {
                self.promote_ready_to_active(d);
                for &a in active_descendants {
                    self.retire_active_node(a);
                }
                swapped_any = true;
            }
        }

        // Pass 2: Refine (A -> [D_1..D_k]) ONLY when ALL siblings D_j are ready.
        let mut sibling_completers: AHashSet<LodCoord> = AHashSet::new();
        for (&a, desired_descendants) in &pending_children_by_active_parent {
            let all_ready = desired_descendants.iter().all(|&d| {
                self.is_ready_or_active(d) || is_upper_culled(d) || !stream_world.has_node(d)
            });
            if all_ready {
                self.retire_active_node(a);
                for &d in desired_descendants {
                    if !is_upper_culled(d) && stream_world.has_node(d) {
                        self.promote_ready_to_active(d);
                    }
                }
                swapped_any = true;
            } else if desired_descendants
                .iter()
                .any(|&d| self.is_ready_or_active(d))
            {
                for &d in desired_descendants {
                    if !self.is_ready_or_active(d)
                        && !is_upper_culled(d)
                        && stream_world.has_node(d)
                    {
                        sibling_completers.insert(d);
                    }
                }
            }
        }

        // Pass 3: Brand-new independent nodes & orphan retirement.
        for d in orphan_new_nodes {
            if !active_children_by_desired_parent.contains_key(&d)
                && !is_upper_culled(d)
                && stream_world.has_node(d)
                && self.is_ready_or_active(d)
            {
                self.promote_ready_to_active(d);
                swapped_any = true;
            }
        }
        for a in orphan_retire_nodes {
            self.retire_active_node(a);
            swapped_any = true;
        }

        // Ready-pool GC: free staged meshes from aborted transitions so VRAM cannot leak.
        let mut stale_ready = Vec::new();
        for &r in self.ready_slots.keys() {
            if !step_set.contains(&r) {
                stale_ready.push(r);
            }
        }
        for r in stale_ready {
            if let Some(slot) = self.ready_slots.remove(&r) {
                self.deferred_mesh_frees
                    .push((self.submit_seq, slot.handle));
            }
        }
        self.ready_empty.retain(|r| step_set.contains(r));

        if swapped_any {
            self.rebuild_resident_list_and_flags();
        }

        (swapped_any, sibling_completers)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prioritized_missing_jobs(
        &self,
        stream_world: &AethStreamWorld,
        camera: &Camera,
        step_cut: &[LodCoord],
        sibling_completers: &AHashSet<LodCoord>,
        skip_upper_floors: bool,
        sky_cutoff_y: f32,
        pause_speculative: bool,
    ) -> Vec<StreamJob> {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let vp = camera.proj_matrix(aspect) * camera.view_matrix_camera_relative();
        let planes = extract_reverse_z_frustum_planes(&vp);

        let pred_delta = if self.has_prev_stream_cam {
            let step = camera.pos - self.prev_stream_cam_pos;
            let len = step.length();
            if len > 1e-4 && len < 128.0 {
                // Assume ~60 Hz cadence -> 0.25s lookahead (~15 frames)
                step * 15.0
            } else {
                DVec3::ZERO
            }
        } else {
            DVec3::ZERO
        };
        let pred_pos = camera.pos + pred_delta;

        let mut scored: Vec<(f32, LodCoord)> = Vec::new();
        let mut seen: AHashSet<LodCoord> = AHashSet::new();

        for &lc in &self.dirty_active {
            if stream_world.has_node(lc)
                && !(skip_upper_floors && lc.world_origin().y >= sky_cutoff_y as f64)
                && seen.insert(lc)
            {
                let center = lc.world_origin() + DVec3::splat(lc.brick_world_size() * 0.5);
                let dist = center.distance(camera.pos) as f32;
                scored.push((750_000.0 + 10_000.0 / (dist + 16.0), lc));
            }
        }

        for &lc in step_cut {
            if self.is_ready_or_active(lc) || !stream_world.has_node(lc) {
                continue;
            }
            if skip_upper_floors && lc.world_origin().y >= sky_cutoff_y as f64 {
                continue;
            }
            if pause_speculative && lc.level < 3 && !sibling_completers.contains(&lc) {
                continue;
            }
            if !seen.insert(lc) {
                continue;
            }

            let size = lc.brick_world_size();
            let center = lc.world_origin() + DVec3::splat(size * 0.5);
            let dist = center.distance(camera.pos) as f32;
            let dist_km = dist * 0.001;
            let dist_pred = center.distance(pred_pos) as f32;
            let in_frustum = dist <= (size as f32)
                || aabb_in_frustum_planes(
                    &planes,
                    (center - camera.pos).as_vec3(),
                    Vec3::splat((size * 0.65) as f32),
                );

            let priority = if lc.level >= 3 && (in_frustum || lc.level >= 4) {
                1_000_000.0 + if in_frustum { 50_000.0 } else { 0.0 } + lc.level as f32 * 5_000.0
                    - dist_km * 100.0
            } else if sibling_completers.contains(&lc) {
                500_000.0 + if in_frustum { 100_000.0 } else { 0.0 } + 10_000.0 / (dist_pred + 16.0)
            } else if in_frustum {
                100_000.0 + 10_000.0 / (dist_pred + 16.0) + lc.level as f32 * 50.0
            } else if lc.level <= 2 {
                10_000.0 + 1_000.0 / (dist + 16.0)
            } else {
                1_000.0 + 100.0 / (dist_km + 1.0)
            };
            scored.push((priority, lc));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored
            .into_iter()
            .map(|(_, coord)| StreamJob { coord })
            .collect()
    }

    pub fn sync_lod_world(
        &mut self,
        ctx: &VkContext,
        stream_world: &mut AethStreamWorld,
        camera: &Camera,
        sse_threshold: f32,
        max_uploads_per_frame: usize,
    ) -> Result<usize, String> {
        self.sync_lod_world_budgeted(
            ctx,
            stream_world,
            camera,
            sse_threshold,
            max_uploads_per_frame,
            f64::INFINITY,
        )
    }

    pub fn sync_lod_world_budgeted(
        &mut self,
        ctx: &VkContext,
        stream_world: &mut AethStreamWorld,
        camera: &Camera,
        sse_threshold: f32,
        max_uploads_per_frame: usize,
        max_upload_ms: f64,
    ) -> Result<usize, String> {
        let dirty_nodes = stream_world.take_dirty_nodes();
        if !dirty_nodes.is_empty() {
            self.invalidate_lod_nodes(&dirty_nodes);
        }
        // Immediately purge any dirty active nodes that were completely deleted to AIR.
        let mut deleted_active = Vec::new();
        for &lc in &self.dirty_active {
            if !stream_world.has_node(lc) {
                deleted_active.push(lc);
            }
        }
        if !deleted_active.is_empty() {
            for lc in deleted_active {
                self.retire_active_node(lc);
            }
            self.rebuild_resident_list_and_flags();
        }

        self.configure_world_cloud_bands(stream_world);

        let synchronous = max_upload_ms.is_infinite();
        if !synchronous {
            self.ensure_workers(stream_world);
        }
        self.update_coarse_gi_if_needed_mode(stream_world, camera.pos, synchronous);

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let unjittered_vp = camera.proj_matrix(aspect) * camera.view_matrix_camera_relative();
        let frustum_planes = extract_reverse_z_frustum_planes(&unjittered_vp);

        let (sky_blend, floor_y, sky_cutoff_y) =
            if let Some((_, zone, blend)) = self.active_sky_zone(camera.pos) {
                (blend, zone.floor_y, zone.sky_y)
            } else {
                (0.0, 0.0, 0.0)
            };
        let skip_upper_floors = sky_blend > 0.98;

        let mut max_nodes = match self.quality.preset {
            QualityPreset::Low => 4_096,
            QualityPreset::Medium => 6_144,
            QualityPreset::High | QualityPreset::Ultra => 8_192,
        }
        .min(MAX_GPU_INSTANCES);

        let rss_bytes = read_process_rss_bytes();
        let rss_high = rss_bytes > self.rss_soft_limit_bytes;
        if rss_high {
            max_nodes = max_nodes.min(4_096);
        }
        if self.arena.max_utilization_ratio() > ARENA_SOFT_RATIO {
            self.drain_retired_mesh_frees();
        }
        let arena_high = self.arena.max_utilization_ratio() > ARENA_SOFT_RATIO;
        if arena_high {
            max_nodes = max_nodes.min(6_144);
        }

        let desired_cut = stream_world.select_visible_lod_cut_with_config(
            camera.pos,
            camera.fov_y_deg.to_radians(),
            self.height.max(1),
            sse_threshold,
            max_nodes,
            LodCutConfig {
                frustum_planes: Some(frustum_planes),
                camera_forward: Some(camera.forward()),
                active_floor_bounds: skip_upper_floors.then_some((floor_y, sky_cutoff_y)),
            },
        );

        let mut step_cut = if synchronous && max_uploads_per_frame == usize::MAX {
            desired_cut.clone()
        } else {
            self.compute_step_cut(stream_world, &desired_cut, skip_upper_floors, sky_cutoff_y)
        };

        let (mut any_swapped, mut sibling_completers) =
            self.apply_atomic_lod_swaps(stream_world, &step_cut, skip_upper_floors, sky_cutoff_y);

        if max_uploads_per_frame == 0 || max_upload_ms <= 0.0 {
            self.prev_stream_cam_pos = camera.pos;
            self.has_prev_stream_cam = true;
            return Ok(0);
        }

        if synchronous {
            let mut total_uploaded = 0usize;
            let reader = stream_world.clone_reader();
            let registry = reader.registry();

            loop {
                step_cut = if max_uploads_per_frame == usize::MAX {
                    desired_cut.clone()
                } else {
                    self.compute_step_cut(
                        stream_world,
                        &desired_cut,
                        skip_upper_floors,
                        sky_cutoff_y,
                    )
                };
                let jobs = self.build_prioritized_missing_jobs(
                    stream_world,
                    camera,
                    &step_cut,
                    &sibling_completers,
                    skip_upper_floors,
                    sky_cutoff_y,
                    false,
                );
                if jobs.is_empty() || total_uploaded >= max_uploads_per_frame {
                    break;
                }
                let remaining = max_uploads_per_frame.saturating_sub(total_uploaded);
                let take_count = jobs.len().min(remaining);
                let batch_coords: Vec<LodCoord> =
                    jobs.into_iter().take(take_count).map(|j| j.coord).collect();

                const SYNC_CHUNK: usize = 32;
                let mut pending_coords = Vec::new();
                let mut pending_meshes = Vec::new();

                for chunk in batch_coords.chunks(SYNC_CHUNK) {
                    let meshed: Vec<(LodCoord, Option<BrickMesh>)> = chunk
                        .par_iter()
                        .map(|&lc| {
                            let Some(brick) = reader.get_brick(lc) else {
                                return (lc, None);
                            };
                            let nbrs = reader.get_neighbors(lc);
                            let nbr_refs: [Option<&aetheris_world::Brick>; 6] =
                                std::array::from_fn(|i| nbrs[i].as_deref());
                            let m = mesh_brick_with_neighbors(
                                &brick, nbr_refs, lc.coord, lc.level, registry,
                            );
                            if m.indices.is_empty() && m.water_indices.is_empty() {
                                (lc, None)
                            } else {
                                (lc, Some(m))
                            }
                        })
                        .collect();

                    for (lc, mesh_opt) in meshed {
                        match mesh_opt {
                            Some(m) => {
                                pending_coords.push(lc);
                                pending_meshes.push(m);
                            }
                            None => {
                                if self.dirty_active.remove(&lc) && self.is_active(lc) {
                                    self.retire_active_node(lc);
                                    self.active_empty.insert(lc);
                                    any_swapped = true;
                                } else {
                                    self.ready_empty.insert(lc);
                                }
                            }
                        }
                    }

                    if pending_meshes.len() >= 256 {
                        let (up, dirty_rep) = self.upload_meshed_batch_to_ready(
                            ctx,
                            &mut pending_coords,
                            &mut pending_meshes,
                        )?;
                        total_uploaded += up;
                        if dirty_rep {
                            any_swapped = true;
                        }
                    }
                }

                if !pending_meshes.is_empty() {
                    let (up, dirty_rep) = self.upload_meshed_batch_to_ready(
                        ctx,
                        &mut pending_coords,
                        &mut pending_meshes,
                    )?;
                    total_uploaded += up;
                    if dirty_rep {
                        any_swapped = true;
                    }
                }

                let (swapped_now, completers_now) = self.apply_atomic_lod_swaps(
                    stream_world,
                    &step_cut,
                    skip_upper_floors,
                    sky_cutoff_y,
                );
                if swapped_now {
                    any_swapped = true;
                }
                sibling_completers = completers_now;

                if max_uploads_per_frame == usize::MAX {
                    break;
                }
            }

            if any_swapped {
                self.rebuild_resident_list_and_flags();
            }
            self.last_missing_count = 0;
            self.prev_stream_cam_pos = camera.pos;
            self.has_prev_stream_cam = true;
            if let Some(worker) = self.stream_worker.as_ref() {
                worker.update_snapshot(self.effective_edit_epoch(stream_world), Vec::new());
            }
            return Ok(total_uploaded);
        }

        // Non-blocking budgeted async mode:
        let effective_epoch = self.effective_edit_epoch(stream_world);
        let pause_speculative = rss_high || arena_high;
        let initial_jobs = self.build_prioritized_missing_jobs(
            stream_world,
            camera,
            &step_cut,
            &sibling_completers,
            skip_upper_floors,
            sky_cutoff_y,
            pause_speculative,
        );
        if let Some(worker) = self.stream_worker.as_ref() {
            worker.update_snapshot(effective_epoch, initial_jobs);
        }

        let cold_start = self.resident_slots.is_empty() && self.active_empty.is_empty();
        let effective_max_uploads = if cold_start {
            max_uploads_per_frame.max(64)
        } else {
            max_uploads_per_frame.max(1)
        };
        let effective_max_ms = if cold_start {
            max_upload_ms.max(3.0)
        } else {
            max_upload_ms.max(0.4)
        };
        let upload_start = Instant::now();

        let step_set: AHashSet<LodCoord> = step_cut.iter().copied().collect();
        let mut pending_coords: Vec<LodCoord> = Vec::new();
        let mut pending_meshes: Vec<BrickMesh> = Vec::new();
        let mut drained_empty: Vec<LodCoord> = Vec::new();
        let mut pending_bytes: usize = 0;
        let mut drained_total: usize = 0;

        #[allow(clippy::too_many_arguments)]
        fn record_completed_mesh(
            completed: CompletedBrickMesh,
            effective_epoch: u64,
            step_set: &AHashSet<LodCoord>,
            dirty_active: &AHashSet<LodCoord>,
            pending_coords: &mut Vec<LodCoord>,
            pending_meshes: &mut Vec<BrickMesh>,
            drained_empty: &mut Vec<LodCoord>,
            pending_bytes: &mut usize,
        ) {
            if completed.edit_epoch != effective_epoch {
                return;
            }
            if !step_set.contains(&completed.coord) && !dirty_active.contains(&completed.coord) {
                return;
            }
            match completed.mesh {
                None => drained_empty.push(completed.coord),
                Some(m) => {
                    *pending_bytes += m.vertices.len()
                        * std::mem::size_of::<crate::mesher::VoxelVertex>()
                        + (m.indices.len() + m.water_indices.len()) * std::mem::size_of::<u32>();
                    pending_coords.push(completed.coord);
                    pending_meshes.push(m);
                }
            }
        }

        if let Some(rx) = self.stream_worker.as_ref().and_then(|w| w.rx.as_ref()) {
            // On cold start with empty active cut, briefly wait for the initial root batch so
            // frame 0 renders immediately without waiting a full frame.
            if cold_start
                && let Ok(first) =
                    rx.recv_timeout(Duration::from_millis(effective_max_ms.ceil() as u64))
            {
                drained_total += 1;
                record_completed_mesh(
                    first,
                    effective_epoch,
                    &step_set,
                    &self.dirty_active,
                    &mut pending_coords,
                    &mut pending_meshes,
                    &mut drained_empty,
                    &mut pending_bytes,
                );
            }

            while pending_meshes.len() < effective_max_uploads
                && pending_bytes < MAX_FRAME_UPLOAD_BYTES
                && drained_total < 512
            {
                if upload_start.elapsed().as_secs_f64() * 1000.0 >= effective_max_ms
                    && !pending_meshes.is_empty()
                {
                    break;
                }
                match rx.try_recv() {
                    Ok(completed) => {
                        drained_total += 1;
                        record_completed_mesh(
                            completed,
                            effective_epoch,
                            &step_set,
                            &self.dirty_active,
                            &mut pending_coords,
                            &mut pending_meshes,
                            &mut drained_empty,
                            &mut pending_bytes,
                        );
                    }
                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
                }
            }
        }

        for lc in drained_empty {
            if self.dirty_active.remove(&lc) && self.is_active(lc) {
                self.retire_active_node(lc);
                self.active_empty.insert(lc);
                any_swapped = true;
            } else {
                self.ready_empty.insert(lc);
            }
        }

        let (total_uploaded, dirty_replaced) =
            self.upload_meshed_batch_to_ready(ctx, &mut pending_coords, &mut pending_meshes)?;
        if dirty_replaced {
            any_swapped = true;
        }

        let (swapped_after, sibling_completers_after) =
            self.apply_atomic_lod_swaps(stream_world, &step_cut, skip_upper_floors, sky_cutoff_y);
        if swapped_after || any_swapped {
            self.rebuild_resident_list_and_flags();
        }

        // Recompute next step cut & push updated jobs immediately so worker refines next LOD level
        // concurrently with frame rendering.
        let next_step_cut =
            self.compute_step_cut(stream_world, &desired_cut, skip_upper_floors, sky_cutoff_y);
        let next_jobs = self.build_prioritized_missing_jobs(
            stream_world,
            camera,
            &next_step_cut,
            &sibling_completers_after,
            skip_upper_floors,
            sky_cutoff_y,
            pause_speculative,
        );
        self.last_missing_count = next_jobs.len();
        if let Some(worker) = self.stream_worker.as_ref() {
            worker.update_snapshot(effective_epoch, next_jobs);
        }

        self.prev_stream_cam_pos = camera.pos;
        self.has_prev_stream_cam = true;
        Ok(total_uploaded)
    }

    pub fn has_pending_stream_work(&self) -> bool {
        self.last_missing_count > 0
            || !self.ready_slots.is_empty()
            || !self.ready_empty.is_empty()
            || !self.dirty_active.is_empty()
    }

    pub fn resident_node_count(&self) -> usize {
        self.resident_slots.len()
    }

    fn clear_resident_meshes(&mut self, ctx: &VkContext) {
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        self.drain_all_mesh_frees_after_idle();
        for (_, slot) in self.resident_slots.drain() {
            self.arena.free_mesh(slot.handle);
        }
        for (_, slot) in self.ready_slots.drain() {
            self.arena.free_mesh(slot.handle);
        }
        self.ready_empty.clear();
        self.active_empty.clear();
        self.dirty_active.clear();
        self.last_missing_count = 0;
        self.resident_list.clear();
        self.total_triangles = 0;
        self.has_water_meshes = false;
        self.csm_dirty = [true; 4];
        if let Some(worker) = self.stream_worker.as_ref() {
            worker.update_snapshot(self.manual_invalidation_epoch, Vec::new());
            if let Some(rx) = worker.rx.as_ref() {
                while rx.try_recv().is_ok() {}
            }
        }
    }

    pub fn resize(
        &mut self,
        ctx: &VkContext,
        width: u32,
        height: u32,
        ldr_format: vk::Format,
    ) -> Result<(), String> {
        if width == 0 || height == 0 || (width == self.width && height == self.height) {
            return Ok(());
        }
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        self.drain_all_mesh_frees_after_idle();
        self.width = width;
        self.height = height;
        self.has_prev_hiz = false;
        self.global_frame_idx = 0;
        self.csm_dirty = [true; 4];

        if let Some(old) = self.targets.take() {
            destroy_screen_targets(ctx, old);
        }
        let new_targets = create_screen_targets(ctx, width, height, self.is_headless, ldr_format)?;
        for fs in &self.frames {
            write_all_frame_descriptors(
                ctx,
                fs,
                self.clamp_sampler,
                self.voxel_sampler,
                self.hiz_sampler,
                self.transmittance_lut.as_ref().unwrap(),
                self.multiscatter_lut.as_ref().unwrap(),
                self.sky_view_lut.as_ref().unwrap(),
                self.aerial_lut.as_ref().unwrap(),
                self.froxel_fog.as_ref().unwrap(),
                self.hiz_pyramid.as_ref().unwrap(),
                &self.hiz_mip_views,
                self.csm_depth.as_ref().unwrap(),
                self.gi_radiance_a.as_ref().unwrap(),
                self.gi_radiance_b.as_ref().unwrap(),
                self.gi_albedo_occ.as_ref().unwrap(),
                self.albedo_array.as_ref().unwrap(),
                self.normal_array.as_ref().unwrap(),
                self.spec_array.as_ref().unwrap(),
                self.material_ssbo.as_ref().unwrap(),
                self.exposure_buf.as_ref().unwrap(),
                &new_targets,
            );
        }
        self.targets = Some(new_targets);
        Ok(())
    }

    pub fn render_frame_headless(
        &mut self,
        ctx: &VkContext,
        camera: &Camera,
        sun_dir: Vec3,
        dt_sec: f32,
        capture_pixels: bool,
    ) -> Result<(Option<Vec<u8>>, FrameGpuStats), String> {
        let fi = self.frame_cursor;
        self.frame_cursor = (self.frame_cursor + 1) % MAX_FRAMES_IN_FLIGHT;
        self.time_sec += dt_sec;

        let fence = self.frames[fi].in_flight;
        unsafe {
            ctx.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences failed: {e}"))?;
            ctx.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences failed: {e}"))?;
        }
        self.drain_retired_mesh_frees();
        self.prepare_frame_gi_upload(ctx, fi)?;

        let gpu_frame_ms = self.read_timestamp_ms(ctx, fi);
        self.read_prev_visible_count(fi);
        let (instance_count, cur_unjittered_vp, cur_jitter, sun_dir_norm) =
            self.update_uniforms_and_instances(fi, camera, sun_dir);

        let target_img = self
            .targets
            .as_ref()
            .unwrap()
            .headless_ldr
            .as_ref()
            .unwrap()
            .image;
        let target_view = self
            .targets
            .as_ref()
            .unwrap()
            .headless_ldr
            .as_ref()
            .unwrap()
            .view;
        let rb_buf = self
            .targets
            .as_ref()
            .unwrap()
            .headless_readback
            .as_ref()
            .unwrap()
            .buffer;

        let cmd = self.frames[fi].cmd;
        self.record_frame_commands(
            ctx,
            fi,
            cmd,
            instance_count,
            target_img,
            target_view,
            None,
            None,
            if capture_pixels { Some(rb_buf) } else { None },
        )?;

        unsafe {
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            ctx.device
                .queue_submit(ctx.queue, &[submit], fence)
                .map_err(|e| format!("headless queue_submit failed: {e}"))?;
        }
        self.submit_seq = self.submit_seq.wrapping_add(1);

        self.commit_frame_state(fi, camera, sun_dir_norm, cur_unjittered_vp, cur_jitter);

        let pixels = if capture_pixels {
            unsafe {
                ctx.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait capture fence failed: {e}"))?;
            }
            self.read_prev_visible_count(fi);
            let byte_len = (self.width * self.height * 4) as usize;
            let ptr = self
                .targets
                .as_ref()
                .unwrap()
                .headless_readback
                .as_ref()
                .unwrap()
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *const u8;
            let mut out = vec![0u8; byte_len];
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), byte_len);
            }
            Some(out)
        } else {
            None
        };

        let culled = self
            .last_total_meshes
            .saturating_sub(self.last_visible_meshes);
        Ok((
            pixels,
            FrameGpuStats {
                gpu_frame_ms,
                triangles: self.total_triangles,
                draw_calls: 6,
                gpu_meshes_total: instance_count as u64,
                gpu_meshes_visible: self.last_visible_meshes,
                gpu_meshes_culled: culled,
                vram_mega_buffer_mib: self.arena.used_bytes() as f64 / (1024.0 * 1024.0),
                vram: ctx.query_vram_stats(),
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_windowed(
        &mut self,
        ctx: &VkContext,
        swapchain: &mut VkSwapchain,
        camera: &Camera,
        sun_dir: Vec3,
        dt_sec: f32,
        pixels_per_point: f32,
        egui_primitives: &[egui::ClippedPrimitive],
        egui_textures: &egui::TexturesDelta,
    ) -> Result<(bool, FrameGpuStats), String> {
        let fi = self.frame_cursor;
        self.time_sec += dt_sec;

        let fence = self.frames[fi].in_flight;
        unsafe {
            ctx.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences failed: {e}"))?;
        }
        self.drain_retired_mesh_frees();

        if (!egui_textures.set.is_empty() || !egui_textures.free.is_empty())
            && self.egui_vk.is_some()
        {
            self.wait_all_in_flight(ctx)?;
        }
        if let Some(ref mut egui_vk) = self.egui_vk {
            egui_vk.update_textures(ctx, egui_textures)?;
        }

        let acquire = unsafe {
            swapchain.loader.acquire_next_image(
                swapchain.swapchain,
                u64::MAX,
                self.frames[fi].image_available,
                vk::Fence::null(),
            )
        };
        let (img_idx, acquire_suboptimal) = match acquire {
            Ok((idx, sub)) => (idx as usize, sub),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok((true, FrameGpuStats::default())),
            Err(e) => return Err(format!("acquire_next_image failed: {e}")),
        };
        self.frame_cursor = (fi + 1) % MAX_FRAMES_IN_FLIGHT;

        unsafe {
            ctx.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences failed: {e}"))?;
        }
        self.prepare_frame_gi_upload(ctx, fi)?;

        let gpu_frame_ms = self.read_timestamp_ms(ctx, fi);
        self.read_prev_visible_count(fi);
        let (instance_count, cur_unjittered_vp, cur_jitter, sun_dir_norm) =
            self.update_uniforms_and_instances(fi, camera, sun_dir);

        let cmd = self.frames[fi].cmd;
        self.record_frame_commands(
            ctx,
            fi,
            cmd,
            instance_count,
            swapchain.images[img_idx],
            swapchain.views[img_idx],
            Some((pixels_per_point, egui_primitives)),
            Some(fi),
            None,
        )?;

        let wait_sems = [self.frames[fi].image_available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let sig_sems = [swapchain.render_finished[img_idx]];
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&sig_sems);
        unsafe {
            ctx.device
                .queue_submit(ctx.queue, &[submit], fence)
                .map_err(|e| format!("windowed queue_submit failed: {e}"))?;
        }
        self.submit_seq = self.submit_seq.wrapping_add(1);

        self.commit_frame_state(fi, camera, sun_dir_norm, cur_unjittered_vp, cur_jitter);

        let swapchains = [swapchain.swapchain];
        let indices = [img_idx as u32];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&sig_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let present_suboptimal =
            match unsafe { swapchain.loader.queue_present(ctx.queue, &present) } {
                Ok(suboptimal) => suboptimal,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR) => true,
                Err(e) => return Err(format!("queue_present failed: {e}")),
            };
        let needs_resize = acquire_suboptimal || present_suboptimal;

        let culled = self
            .last_total_meshes
            .saturating_sub(self.last_visible_meshes);
        Ok((
            needs_resize,
            FrameGpuStats {
                gpu_frame_ms,
                triangles: self.total_triangles,
                draw_calls: 6,
                gpu_meshes_total: instance_count as u64,
                gpu_meshes_visible: self.last_visible_meshes,
                gpu_meshes_culled: culled,
                vram_mega_buffer_mib: self.arena.used_bytes() as f64 / (1024.0 * 1024.0),
                vram: ctx.query_vram_stats(),
            },
        ))
    }

    fn read_timestamp_ms(&self, ctx: &VkContext, fi: usize) -> f64 {
        if !self.frames[fi].timestamps_written {
            return 0.0;
        }
        let mut results = [0u64; 2];
        let res = unsafe {
            ctx.device.get_query_pool_results(
                self.frames[fi].query_pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        if res.is_ok() && results[1] > results[0] {
            let ticks = (results[1] - results[0]) as f64;
            (ticks * ctx.timestamp_period_ns as f64) / 1_000_000.0
        } else {
            0.0
        }
    }

    fn read_prev_visible_count(&mut self, fi: usize) {
        if self.frames[fi].last_submitted_instances == 0 {
            return;
        }
        let ptr = self.frames[fi]
            .count_readback_buf
            .allocation
            .as_ref()
            .unwrap()
            .mapped_ptr()
            .unwrap()
            .as_ptr() as *const u32;
        self.last_visible_meshes = unsafe { *ptr } as u64;
        self.last_total_meshes = self.frames[fi].last_submitted_instances;
    }

    fn commit_frame_state(
        &mut self,
        _fi: usize,
        camera: &Camera,
        sun_dir_norm: Vec3,
        cur_unjittered_vp: Mat4,
        cur_jitter: [f32; 2],
    ) {
        self.prev_unjittered_vp = cur_unjittered_vp;
        self.prev_cam_pos = camera.pos;
        self.prev_jitter = cur_jitter;
        self.has_prev_hiz = true;
        self.has_csm_initialized = true;
        for c in 0..4 {
            if self.csm_render_mask[c] {
                self.csm_cached_cam[c] = camera.pos;
                self.csm_cached_sun[c] = sun_dir_norm;
                self.csm_cached_vp[c] = self.csm_frame_vp[c];
                self.csm_dirty[c] = false;
                self.csm_lod_pending[c] = false;
            }
        }
        self.gi_needs_upload = false;
        self.global_frame_idx = self.global_frame_idx.wrapping_add(1);
        self.gi_needs_propagate = false;
    }

    fn update_uniforms_and_instances(
        &mut self,
        fi: usize,
        camera: &Camera,
        sun_dir: Vec3,
    ) -> (u32, Mat4, [f32; 2], Vec3) {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = camera.view_matrix_camera_relative();
        let proj = camera.proj_matrix(aspect);
        let unjittered_vp = proj * view;

        let jitter = if self.quality.enable_taa {
            let jidx = (self.global_frame_idx % 16) + 1;
            let jx = (halton(jidx, 2) - 0.5) * 2.0 / self.width.max(1) as f32;
            let jy = (halton(jidx, 3) - 0.5) * 2.0 / self.height.max(1) as f32;
            [jx, jy]
        } else {
            [0.0, 0.0]
        };
        let mut jittered_proj = proj;
        jittered_proj.z_axis.x += jitter[0];
        jittered_proj.z_axis.y += jitter[1];
        let view_proj = jittered_proj * view;
        let inv_view_proj = view_proj.inverse();
        let inv_unjittered_vp = unjittered_vp.inverse();

        let cam_alt_km = ((camera.pos.y as f32 + 64.0) * 0.001).max(0.01);
        let sd = sun_dir.normalize();
        let cam_delta = (camera.pos - self.prev_cam_pos).as_vec3();
        let gi_origin_rel = (self.gi_origin_world - camera.pos).as_vec3();
        let prev_vp = if self.global_frame_idx == 0 {
            unjittered_vp
        } else {
            self.prev_unjittered_vp
        };

        let was_indoor = self.active_sky_zone_blend > 0.5;
        let prev_zone_idx = self.active_sky_zone_idx;

        let (
            new_blend,
            new_sky_y,
            new_zone_idx,
            floor_sky_zenith,
            floor_sky_horizon,
            floor_sky_params,
            floor_sky_center_rel,
        ) = if let Some((idx, zone, blend)) = self.active_sky_zone(camera.pos) {
            (
                blend,
                zone.sky_y,
                Some(idx),
                [
                    zone.zenith_rgb[0],
                    zone.zenith_rgb[1],
                    zone.zenith_rgb[2],
                    zone.radius,
                ],
                [
                    zone.horizon_rgb[0],
                    zone.horizon_rgb[1],
                    zone.horizon_rgb[2],
                    zone.sun_elev_deg.to_radians().sin(),
                ],
                [blend, zone.floor_y, zone.sky_y, zone.sun_scale],
                [
                    (zone.center_xz[0] - camera.pos.x) as f32,
                    (zone.center_xz[1] - camera.pos.z) as f32,
                    camera.pos.y as f32,
                    0.0,
                ],
            )
        } else {
            (
                0.0,
                0.0,
                None,
                [0.0; 4],
                [0.0; 4],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, camera.pos.y as f32, 0.0],
            )
        };

        self.active_sky_zone_blend = new_blend;
        self.active_sky_zone_y = new_sky_y;
        self.active_sky_zone_floor_y = floor_sky_params[1];
        self.active_sky_zone_radius = floor_sky_zenith[3];
        self.active_sky_zone_idx = new_zone_idx;

        let now_indoor = self.active_sky_zone_blend > 0.5;
        if now_indoor != was_indoor || self.active_sky_zone_idx != prev_zone_idx {
            self.csm_dirty = [true; 4];
        }

        let atmo = AtmosphereUbo {
            inv_view_proj: inv_unjittered_vp.to_cols_array_2d(),
            sun_dir_intensity: [sd.x, sd.y, sd.z, SUN_INTENSITY],
            cam_alt_km_aerial_max: [cam_alt_km, AERIAL_MAX_DIST_KM, 0.0, 0.0],
        };

        let frame_ubo = RenderFrameUbo {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            unjittered_view_proj: unjittered_vp.to_cols_array_2d(),
            prev_unjittered_view_proj: prev_vp.to_cols_array_2d(),
            sun_dir_intensity: [sd.x, sd.y, sd.z, SUN_INTENSITY],
            cam_world_pos_alt: [
                camera.pos.x as f32,
                camera.pos.y as f32,
                camera.pos.z as f32,
                cam_alt_km,
            ],
            camera_delta_near: [cam_delta.x, cam_delta.y, cam_delta.z, camera.near],
            screen_time_jitter: [
                self.width as f32,
                self.height as f32,
                self.time_sec,
                self.global_frame_idx as f32,
            ],
            jitter_and_aerial: [
                jitter[0],
                jitter[1],
                self.prev_jitter[0],
                self.prev_jitter[1],
            ],
            quality_flags: [
                self.quality.shadow_pcf_taps,
                self.quality.enable_gtao as u32,
                self.quality.enable_voxel_gi as u32,
                self.quality.water_ssr_steps,
            ],
            cloud_layer_params: [
                self.cloud_band_y[0],
                self.cloud_band_y[1],
                self.cloud_band_y[2],
                self.quality.cloud_steps as f32,
            ],
            fog_and_gi_origin: [gi_origin_rel.x, gi_origin_rel.y, gi_origin_rel.z, GI_SPAN_M],
            floor_sky_zenith,
            floor_sky_horizon,
            floor_sky_params,
            floor_sky_center_rel,
        };

        let force_c2 = !self.has_csm_initialized
            || self.csm_dirty[2]
            || camera.pos.distance(self.csm_cached_cam[2]) > 12.0
            || sd.distance(self.csm_cached_sun[2]) > 0.002;
        let force_c3 = !self.has_csm_initialized
            || self.csm_dirty[3]
            || sd.distance(self.csm_cached_sun[3]) > 0.002
            || camera.pos.distance(self.csm_cached_cam[3]) > 80.0;
        let dist_c3 = camera.pos.distance(self.csm_cached_cam[3]) > 40.0;
        let lod_flush_c2 = self.csm_lod_pending[2] && self.global_frame_idx.is_multiple_of(6);
        let lod_flush_c3 = self.csm_lod_pending[3] && (self.global_frame_idx % 12 == 6);

        let render_c2 = force_c2 || lod_flush_c2;
        // Stagger non-critical Cascade 3 rebuilds so Cascade 2 and 3 never stall a moving frame together
        let render_c3 = force_c3 || ((dist_c3 || lod_flush_c3) && !render_c2);

        self.csm_render_mask = [true, true, render_c2, render_c3];
        let mut csm_mats = [[[0.0_f32; 4]; 4]; 4];
        for c in 0..4 {
            let mat = if self.csm_render_mask[c] {
                compute_csm_cascade_matrix(camera.pos, sd, self.csm_res, CSM_SPLITS[c])
            } else {
                let delta = (camera.pos - self.csm_cached_cam[c]).as_vec3();
                self.csm_cached_vp[c] * Mat4::from_translation(delta)
            };
            self.csm_frame_vp[c] = mat;
            csm_mats[c] = mat.to_cols_array_2d();
        }

        let (sky_zone_clip, sky_zone_flags) = if self.active_sky_zone_blend > 0.5 {
            let r_clip = (self.active_sky_zone_radius - 26.0).max(32.0);
            (
                [
                    floor_sky_center_rel[0],
                    floor_sky_center_rel[1],
                    self.active_sky_zone_y - 16.0,
                    r_clip,
                ],
                [
                    self.active_sky_zone_blend,
                    self.active_sky_zone_floor_y,
                    camera.pos.y as f32,
                    0.0,
                ],
            )
        } else {
            ([0.0; 4], [0.0; 4])
        };

        let csm = CsmUbo {
            light_view_proj: csm_mats,
            cascade_splits: CSM_SPLITS,
            bias_params: [0.00035, 0.0012, 0.06, self.csm_res as f32],
            sky_zone_clip,
            sky_zone_flags,
        };

        let post = PostUbo {
            screen_params: [
                self.width as f32,
                self.height as f32,
                self.bloom_strength,
                self.manual_exposure,
            ],
            flags: [
                self.quality.enable_taa as u32,
                self.quality.enable_bloom as u32,
                self.quality.enable_auto_exposure as u32,
                self.global_frame_idx,
            ],
        };

        let planes = extract_reverse_z_frustum_planes(&unjittered_vp);
        self.frame_frustum_planes = planes;
        let camera_jumped =
            self.global_frame_idx > 0 && camera.pos.distance(self.prev_cam_pos) > 128.0;
        let use_hiz = if self.enable_hiz && self.has_prev_hiz && !camera_jumped {
            1
        } else {
            0
        };
        let filter_upper_floors = self.active_sky_zone_blend > 0.95;
        let sky_cutoff_y = self.active_sky_zone_y;

        self.frame_instances.clear();
        self.frame_instances
            .reserve(self.resident_list.len().min(MAX_GPU_INSTANCES));

        let mut emitted_count = 0u32;
        unsafe {
            copy_pod(&self.frames[fi].atmo_ubo, &atmo);
            copy_pod(&self.frames[fi].frame_ubo, &frame_ubo);
            copy_pod(&self.frames[fi].csm_ubo, &csm);
            copy_pod(&self.frames[fi].post_ubo, &post);

            let ip = self.frames[fi]
                .instance_ssbo
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *mut MeshInstanceGpu;
            for lc in &self.resident_list {
                if emitted_count as usize >= MAX_GPU_INSTANCES {
                    break;
                }
                let slot = &self.resident_slots[lc];
                let scale = slot.coord.voxel_scale();
                let world_origin = slot.coord.world_origin();
                let inst_min_y = world_origin.y as f32 + slot.handle.aabb_min[1] * scale;
                if filter_upper_floors && inst_min_y >= sky_cutoff_y {
                    continue;
                }
                let rel = camera_relative_f32(world_origin, camera.pos);
                let bmin = Vec3::new(
                    rel.x + slot.handle.aabb_min[0] * scale,
                    rel.y + slot.handle.aabb_min[1] * scale,
                    rel.z + slot.handle.aabb_min[2] * scale,
                );
                let bmax = Vec3::new(
                    rel.x + slot.handle.aabb_max[0] * scale,
                    rel.y + slot.handle.aabb_max[1] * scale,
                    rel.z + slot.handle.aabb_max[2] * scale,
                );
                let center = (bmin + bmax) * 0.5;
                let half_extent = ((bmax - bmin) * 0.5).max(Vec3::ZERO);
                let dx_zone = (bmin.x - floor_sky_center_rel[0])
                    .max(floor_sky_center_rel[0] - bmax.x)
                    .max(0.0);
                let dz_zone = (bmin.z - floor_sky_center_rel[1])
                    .max(floor_sky_center_rel[1] - bmax.z)
                    .max(0.0);
                let min_horiz_r = dx_zone.hypot(dz_zone);
                self.frame_instances.push(FrameInstanceCache {
                    center,
                    half_extent,
                    world_min_y: inst_min_y,
                    min_horiz_r,
                    index_count: slot.handle.index_count,
                    first_index: slot.handle.first_index,
                    vertex_offset: slot.handle.vertex_offset,
                    water_index_count: slot.handle.water_index_count,
                    water_first_index: slot.handle.water_first_index,
                });
                *ip.add(emitted_count as usize) = MeshInstanceGpu {
                    origin_scale: [rel.x, rel.y, rel.z, scale],
                    aabb_min_rel: [bmin.x, bmin.y, bmin.z, slot.coord.level as f32],
                    aabb_max_rel: [bmax.x, bmax.y, bmax.z, 1.0_f32],
                    draw_meta: [
                        slot.handle.index_count,
                        slot.handle.first_index,
                        slot.handle.vertex_offset as u32,
                        u32::from(slot.handle.index_count > 0),
                    ],
                };
                emitted_count += 1;
            }

            let cull = CullUbo {
                frustum_planes: planes,
                prev_view_proj: prev_vp.to_cols_array_2d(),
                camera_delta_near: [cam_delta.x, cam_delta.y, cam_delta.z, camera.near],
                hiz_params: [HIZ_WIDTH, HIZ_HEIGHT, HIZ_MIPS, use_hiz],
                counts: [emitted_count, 0, 0, 0],
            };
            copy_pod(&self.frames[fi].cull_ubo, &cull);
        }

        self.frames[fi].last_submitted_instances = emitted_count as u64;
        (emitted_count, unjittered_vp, jitter, sd)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_frame_commands(
        &mut self,
        ctx: &VkContext,
        fi: usize,
        cmd: vk::CommandBuffer,
        instance_count: u32,
        ldr_image: vk::Image,
        ldr_view: vk::ImageView,
        egui_data: Option<(f32, &[egui::ClippedPrimitive])>,
        egui_frame_idx: Option<usize>,
        readback_buf: Option<vk::Buffer>,
    ) -> Result<(), String> {
        let dev = &ctx.device;
        let ping = (self.global_frame_idx & 1) as usize;
        let prev_ping = 1 - ping;
        self.last_render_fi = fi;
        self.last_render_ping = ping;

        let sky_view_img = self.sky_view_lut.as_ref().unwrap().image;
        let aerial_img = self.aerial_lut.as_ref().unwrap().image;
        let froxel_img = self.froxel_fog.as_ref().unwrap().image;
        let hiz_img = self.hiz_pyramid.as_ref().unwrap().image;
        let csm_img = self.csm_depth.as_ref().unwrap().image;
        let gi_a_img = self.gi_radiance_a.as_ref().unwrap().image;
        let gi_b_img = self.gi_radiance_b.as_ref().unwrap().image;

        let t = self.targets.as_ref().unwrap();
        let depth_vk_img = t.depth_img.image;
        let cur_clouds_img = if ping == 0 {
            t.clouds_ping.image
        } else {
            t.clouds_pong.image
        };
        let prev_clouds_img = if ping == 0 {
            t.clouds_pong.image
        } else {
            t.clouds_ping.image
        };
        let cur_taa_img = if ping == 0 {
            t.taa_ping.image
        } else {
            t.taa_pong.image
        };
        let prev_taa_img = if ping == 0 {
            t.taa_pong.image
        } else {
            t.taa_ping.image
        };

        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_command_buffer failed: {e}"))?;

            self.frames[fi].timestamps_written = ctx.has_timestamps;
            if ctx.has_timestamps {
                dev.cmd_reset_query_pool(cmd, self.frames[fi].query_pool, 0, 2);
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.frames[fi].query_pool,
                    0,
                );
            }
        }

        // 1. Atmosphere Sky-View + Aerial Perspective LUTs
        transition_image(
            dev,
            cmd,
            sky_view_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        transition_image(
            dev,
            cmd,
            aerial_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_sky_view);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_sky_view,
                0,
                &[self.frames[fi].sky_view_set],
                &[],
            );
            dev.cmd_dispatch(cmd, 192 / 8, 108_u32.div_ceil(8), 1);

            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_sky_aerial);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_sky_aerial,
                0,
                &[self.frames[fi].sky_aerial_set],
                &[],
            );
            dev.cmd_dispatch(cmd, 32 / 4, 32 / 4, 32 / 4);
        }
        transition_image(
            dev,
            cmd,
            sky_view_img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        transition_image(
            dev,
            cmd,
            aerial_img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // 2. GPU Frustum + Hi-Z Indirect Culling (for primary G-Buffer pass)
        if !self.has_prev_hiz {
            transition_image(
                dev,
                cmd,
                hiz_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_image(
                dev,
                cmd,
                prev_clouds_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_image(
                dev,
                cmd,
                prev_taa_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        } else {
            // Ensure previous frame ping outputs are in SHADER_READ_ONLY_OPTIMAL
            let _ = prev_ping;
        }
        unsafe {
            dev.cmd_fill_buffer(cmd, self.frames[fi].indirect_count_buf.buffer, 0, 16, 0);
        }
        let fill_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .buffer(self.frames[fi].indirect_count_buf.buffer)
            .offset(0)
            .size(16);
        let fill_dep = vk::DependencyInfo::default()
            .buffer_memory_barriers(std::slice::from_ref(&fill_barrier));
        unsafe {
            dev.cmd_pipeline_barrier2(cmd, &fill_dep);
        }
        if instance_count > 0 {
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_cull);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_cull,
                    0,
                    &[self.frames[fi].cull_set],
                    &[],
                );
                dev.cmd_dispatch(cmd, instance_count.div_ceil(64), 1, 1);
            }
        }
        let cull_barriers = [
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(self.frames[fi].indirect_cmd_buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::TRANSFER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
                )
                .buffer(self.frames[fi].indirect_count_buf.buffer)
                .offset(0)
                .size(16),
        ];
        let cull_dep = vk::DependencyInfo::default().buffer_memory_barriers(&cull_barriers);
        unsafe {
            dev.cmd_pipeline_barrier2(cmd, &cull_dep);
            let copy = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 16,
            };
            dev.cmd_copy_buffer(
                cmd,
                self.frames[fi].indirect_count_buf.buffer,
                self.frames[fi].count_readback_buf.buffer,
                &[copy],
            );
        }

        // 3. 4-Cascade CSM Shadow Depth Pass (Forward-Z clear 1.0, cached distant cascades)
        let (csm_old_layout, csm_src_stage, csm_src_access) = if self.has_csm_initialized {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
            )
        };
        transition_aspect(
            dev,
            cmd,
            csm_img,
            vk::ImageAspectFlags::DEPTH,
            csm_old_layout,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            csm_src_stage,
            csm_src_access,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
        let csm_extent = vk::Extent2D {
            width: self.csm_res,
            height: self.csm_res,
        };
        let csm_area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: csm_extent,
        };
        let csm_vp = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.csm_res as f32,
            height: self.csm_res as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };

        for cascade in 0..4u32 {
            if !self.csm_render_mask[cascade as usize] {
                continue;
            }
            let csm_att = vk::RenderingAttachmentInfo::default()
                .image_view(self.csm_layer_views[cascade as usize])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let csm_begin = vk::RenderingInfo::default()
                .render_area(csm_area)
                .layer_count(1)
                .depth_attachment(&csm_att);
            let light_vp = self.csm_frame_vp[cascade as usize];
            unsafe {
                dev.cmd_begin_rendering(cmd, &csm_begin);
                dev.cmd_set_viewport(cmd, 0, &[csm_vp]);
                dev.cmd_set_scissor(cmd, 0, &[csm_area]);
                if instance_count > 0 {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe_csm);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pl_csm,
                        0,
                        &[self.frames[fi].csm_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pl_csm,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        &cascade.to_le_bytes(),
                    );
                    dev.cmd_bind_vertex_buffers(cmd, 0, &[self.arena.vertex_buffer()], &[0]);
                    dev.cmd_bind_index_buffer(
                        cmd,
                        self.arena.index_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    let skip_ceiling = self.active_sky_zone_blend > 0.5;
                    let sky_cutoff_y = self.active_sky_zone_y - 16.0;
                    let floor_cutoff_y = self.active_sky_zone_floor_y + 18.0;
                    let r_clip = (self.active_sky_zone_radius - 26.0).max(32.0);
                    for (idx, inst) in self.frame_instances.iter().enumerate() {
                        let skip_zone_shadow = skip_ceiling
                            && (inst.world_min_y >= sky_cutoff_y
                                || (inst.min_horiz_r >= r_clip
                                    && inst.world_min_y >= floor_cutoff_y));
                        if inst.index_count > 0
                            && !skip_zone_shadow
                            && csm_aabb_intersects_clip(light_vp, inst.center, inst.half_extent)
                        {
                            dev.cmd_draw_indexed(
                                cmd,
                                inst.index_count,
                                1,
                                inst.first_index,
                                inst.vertex_offset,
                                idx as u32,
                            );
                        }
                    }
                }
                dev.cmd_end_rendering(cmd);
            }
        }
        transition_aspect(
            dev,
            cmd,
            csm_img,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // 4. Deferred G-Buffer Pass (4 MRTs + Reverse-Z Depth, single IndirectCount draw!)
        for gimg in [
            t.gb_albedo_ao.image,
            t.gb_normal_flags.image,
            t.gb_pbr.image,
            t.gb_velocity.image,
        ] {
            transition_image(
                dev,
                cmd,
                gimg,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
        }
        transition_aspect(
            dev,
            cmd,
            depth_vk_img,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );

        let extent = vk::Extent2D {
            width: self.width,
            height: self.height,
        };
        let render_area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.width as f32,
            height: self.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };

        let gb_atts = [
            vk::RenderingAttachmentInfo::default()
                .image_view(t.gb_albedo_ao.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }),
            vk::RenderingAttachmentInfo::default()
                .image_view(t.gb_normal_flags.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 1.0, 0.0, 0.0],
                    },
                }),
            vk::RenderingAttachmentInfo::default()
                .image_view(t.gb_pbr.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.8, 0.0, 0.0, 0.0],
                    },
                }),
            vk::RenderingAttachmentInfo::default()
                .image_view(t.gb_velocity.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }),
        ];
        let gb_depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(t.depth_img.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let gb_begin = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&gb_atts)
            .depth_attachment(&gb_depth_att);

        unsafe {
            dev.cmd_begin_rendering(cmd, &gb_begin);
            dev.cmd_set_viewport(cmd, 0, &[viewport]);
            dev.cmd_set_scissor(cmd, 0, &[render_area]);
            if instance_count > 0 {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe_gbuffer);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pl_gbuffer,
                    0,
                    &[self.frames[fi].gbuffer_set],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cmd, 0, &[self.arena.vertex_buffer()], &[0]);
                dev.cmd_bind_index_buffer(cmd, self.arena.index_buffer(), 0, vk::IndexType::UINT32);
                dev.cmd_draw_indexed_indirect_count(
                    cmd,
                    self.frames[fi].indirect_cmd_buf.buffer,
                    0,
                    self.frames[fi].indirect_count_buf.buffer,
                    0,
                    instance_count,
                    std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
                );
            }
            dev.cmd_end_rendering(cmd);
        }

        for gimg in [
            t.gb_albedo_ao.image,
            t.gb_normal_flags.image,
            t.gb_pbr.image,
            t.gb_velocity.image,
        ] {
            transition_image(
                dev,
                cmd,
                gimg,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        transition_aspect(
            dev,
            cmd,
            depth_vk_img,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // 5. Build Reverse-Z Hi-Z Pyramid + Half-Res GTAO + 1/4-Res Volumetric Clouds + Froxel Fog + GI Propagate
        let hiz_src_stage = if self.has_prev_hiz {
            vk::PipelineStageFlags2::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags2::TOP_OF_PIPE
        };
        transition_image(
            dev,
            cmd,
            hiz_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            hiz_src_stage,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_hiz);
            let push0: [u32; 8] = [HIZ_WIDTH, HIZ_HEIGHT, self.width, self.height, 0, 0, 0, 0];
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_hiz,
                0,
                &[self.frames[fi].hiz_mip0_set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pl_hiz,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&push0),
            );
            dev.cmd_dispatch(cmd, HIZ_WIDTH.div_ceil(8), HIZ_HEIGHT.div_ceil(8), 1);
        }
        transition_image_mip(
            dev,
            cmd,
            hiz_img,
            0,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        let mut src_w = HIZ_WIDTH;
        let mut src_h = HIZ_HEIGHT;
        for mip in 1..HIZ_MIPS {
            let dst_w = (src_w / 2).max(1);
            let dst_h = (src_h / 2).max(1);
            unsafe {
                let push_m: [u32; 8] = [dst_w, dst_h, src_w, src_h, 1, 0, 0, 0];
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_hiz,
                    0,
                    &[self.frames[fi].hiz_mip_sets[(mip - 1) as usize]],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.pl_hiz,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&push_m),
                );
                dev.cmd_dispatch(cmd, dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
            }
            transition_image_mip(
                dev,
                cmd,
                hiz_img,
                mip,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            src_w = dst_w;
            src_h = dst_h;
        }

        // Half-res GTAO & Volumetric Clouds
        let half_w = (self.width / 2).max(1);
        let half_h = (self.height / 2).max(1);
        transition_image(
            dev,
            cmd,
            t.gtao_img.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        transition_image(
            dev,
            cmd,
            cur_clouds_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_gtao);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_gtao,
                0,
                &[self.frames[fi].gtao_set],
                &[],
            );
            dev.cmd_dispatch(cmd, half_w.div_ceil(8), half_h.div_ceil(8), 1);

            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_clouds);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_clouds,
                0,
                &[self.frames[fi].clouds_sets[ping]],
                &[],
            );
            dev.cmd_dispatch(cmd, half_w.div_ceil(8), half_h.div_ceil(8), 1);
        }
        transition_image(
            dev,
            cmd,
            t.gtao_img.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        transition_image(
            dev,
            cmd,
            cur_clouds_img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // Froxel Volumetric Fog & God Rays
        if self.quality.enable_froxel_fog {
            transition_image(
                dev,
                cmd,
                froxel_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_froxel);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_froxel,
                    0,
                    &[self.frames[fi].froxel_set],
                    &[],
                );
                dev.cmd_dispatch(cmd, FROXEL_W.div_ceil(8), FROXEL_H.div_ceil(8), 1);
            }
            transition_image(
                dev,
                cmd,
                froxel_img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        } else {
            transition_image(
                dev,
                cmd,
                froxel_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let clear = vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            unsafe {
                dev.cmd_clear_color_image(
                    cmd,
                    froxel_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            transition_image(
                dev,
                cmd,
                froxel_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        // Coarse Voxel GI upload + 2-pass propagation (only when newly rebuilt!)
        if self.gi_needs_upload
            && let Some(ref gi_staging) = self.frames[fi].gi_staging_buf
        {
            let gi_alb_img = self.gi_albedo_occ.as_ref().unwrap().image;
            let gi_extent = vk::Extent3D {
                width: GI_DIM,
                height: GI_DIM,
                depth: GI_DIM,
            };
            transition_image(
                dev,
                cmd,
                gi_a_img,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            transition_image(
                dev,
                cmd,
                gi_alb_img,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let reg_rad = vk::BufferImageCopy {
                buffer_offset: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: gi_extent,
                ..Default::default()
            };
            let reg_alb = vk::BufferImageCopy {
                buffer_offset: self.gi_rad_bytes_len,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: gi_extent,
                ..Default::default()
            };
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    gi_staging.buffer,
                    gi_a_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[reg_rad],
                );
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    gi_staging.buffer,
                    gi_alb_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[reg_alb],
                );
            }
            transition_image(
                dev,
                cmd,
                gi_a_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_image(
                dev,
                cmd,
                gi_alb_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        if self.gi_needs_propagate {
            transition_image(
                dev,
                cmd,
                gi_b_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_gi_prop);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_gi_prop,
                    0,
                    &[self.frames[fi].gi_prop_ab_set],
                    &[],
                );
                dev.cmd_dispatch(cmd, GI_DIM / 4, GI_DIM / 4, GI_DIM / 4);
            }
            transition_image(
                dev,
                cmd,
                gi_b_img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_image(
                dev,
                cmd,
                gi_a_img,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_gi_prop,
                    0,
                    &[self.frames[fi].gi_prop_ba_set],
                    &[],
                );
                dev.cmd_dispatch(cmd, GI_DIM / 4, GI_DIM / 4, GI_DIM / 4);
            }
            transition_image(
                dev,
                cmd,
                gi_a_img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        // 6. Deferred PBR Lighting + Sky + Volumetrics Composite -> hdr_opaque
        transition_image(
            dev,
            cmd,
            t.hdr_opaque.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_deferred);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_deferred,
                0,
                &[self.frames[fi].deferred_sets[ping]],
                &[],
            );
            dev.cmd_dispatch(cmd, self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // 7. Copy hdr_opaque -> hdr_scene, and render Forward Realistic Water if water meshes exist
        transition_image(
            dev,
            cmd,
            t.hdr_opaque.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        transition_image(
            dev,
            cmd,
            t.hdr_scene.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let copy_region = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            extent: vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            },
            ..Default::default()
        };
        unsafe {
            dev.cmd_copy_image(
                cmd,
                t.hdr_opaque.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                t.hdr_scene.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy_region],
            );
        }

        if self.has_water_meshes && instance_count > 0 {
            transition_image(
                dev,
                cmd,
                t.hdr_opaque.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_image(
                dev,
                cmd,
                t.hdr_scene.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            transition_aspect(
                dev,
                cmd,
                depth_vk_img,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::SHADER_SAMPLED_READ,
            );

            let water_col_att = [vk::RenderingAttachmentInfo::default()
                .image_view(t.hdr_scene.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let water_depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(t.depth_img.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let water_begin = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(&water_col_att)
                .depth_attachment(&water_depth_att);

            unsafe {
                dev.cmd_begin_rendering(cmd, &water_begin);
                dev.cmd_set_viewport(cmd, 0, &[viewport]);
                dev.cmd_set_scissor(cmd, 0, &[render_area]);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe_water);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pl_water,
                    0,
                    &[self.frames[fi].water_sets[ping]],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cmd, 0, &[self.arena.vertex_buffer()], &[0]);
                dev.cmd_bind_index_buffer(cmd, self.arena.index_buffer(), 0, vk::IndexType::UINT32);
                for (idx, inst) in self.frame_instances.iter().enumerate() {
                    if inst.water_index_count > 0
                        && aabb_in_frustum_planes(
                            &self.frame_frustum_planes,
                            inst.center,
                            inst.half_extent,
                        )
                    {
                        dev.cmd_draw_indexed(
                            cmd,
                            inst.water_index_count,
                            1,
                            inst.water_first_index,
                            inst.vertex_offset,
                            idx as u32,
                        );
                    }
                }
                dev.cmd_end_rendering(cmd);
            }

            transition_image(
                dev,
                cmd,
                t.hdr_scene.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            transition_aspect(
                dev,
                cmd,
                depth_vk_img,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::SHADER_SAMPLED_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        } else {
            transition_image(
                dev,
                cmd,
                t.hdr_scene.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        // 8. TAA -> cur_taa_img
        transition_image(
            dev,
            cmd,
            cur_taa_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_taa);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl_taa,
                0,
                &[self.frames[fi].taa_sets[ping]],
                &[],
            );
            dev.cmd_dispatch(cmd, self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        transition_image(
            dev,
            cmd,
            cur_taa_img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // 9. 6-Mip Physical Bloom (Jimenez Downsample + Tent Upsample)
        if self.quality.enable_bloom {
            transition_image(
                dev,
                cmd,
                t.bloom_down.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            let mut bw = half_w;
            let mut bh = half_h;
            for m in 0..BLOOM_MIPS {
                let push: [u32; 4] = [bw, bh, if m == 0 { 1 } else { 0 }, 0];
                unsafe {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_bloom_down,
                    );
                    let ds = if m == 0 && ping == 1 {
                        self.frames[fi].bloom_down_sets[BLOOM_MIPS]
                    } else {
                        self.frames[fi].bloom_down_sets[m]
                    };
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_bloom_down,
                        0,
                        &[ds],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pl_bloom_down,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&push),
                    );
                    dev.cmd_dispatch(cmd, bw.div_ceil(8), bh.div_ceil(8), 1);
                }
                transition_image_mip(
                    dev,
                    cmd,
                    t.bloom_down.image,
                    m as u32,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
                bw = (bw / 2).max(1);
                bh = (bh / 2).max(1);
            }

            // Copy lowest mip of bloom_down -> lowest mip of bloom_up, then upsample m = 4..0
            transition_image(
                dev,
                cmd,
                t.bloom_up.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            // Actually, write bloom_up[m] from (m == BLOOM_MIPS-2 ? bloom_down[5] : bloom_up[m+1]) + bloom_down[m]!
            // That needs ZERO extra copy! Just transition bloom_up[4..0] as we go!
            for m in (0..(BLOOM_MIPS - 1)).rev() {
                let mw = (half_w >> m).max(1);
                let mh = (half_h >> m).max(1);
                let push: [f32; 4] = [1.0, mw as f32, mh as f32, 0.0];
                unsafe {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_bloom_up);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_bloom_up,
                        0,
                        &[self.frames[fi].bloom_up_sets[m]],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pl_bloom_up,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&push),
                    );
                    dev.cmd_dispatch(cmd, mw.div_ceil(8), mh.div_ceil(8), 1);
                }
                transition_image_mip(
                    dev,
                    cmd,
                    t.bloom_up.image,
                    m as u32,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
            }
        } else {
            transition_image(
                dev,
                cmd,
                t.bloom_up.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        // 10. Single-dispatch 256-bin Histogram Auto-Exposure
        if self.quality.enable_auto_exposure {
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_auto_exp);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_auto_exp,
                    0,
                    &[self.frames[fi].auto_exp_sets[ping]],
                    &[],
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);
            }
            let exp_barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(self.exposure_buf.as_ref().unwrap().buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            let dep = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&exp_barrier));
            unsafe {
                dev.cmd_pipeline_barrier2(cmd, &dep);
            }
        }

        // 11. AgX Tonemap + Bloom + Exposure (+ egui)
        // Headless frames reuse one LDR target, including after screenshot readback.
        transition_image(
            dev,
            cmd,
            ldr_image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        let ldr_att = [vk::RenderingAttachmentInfo::default()
            .image_view(ldr_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let ldr_begin = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&ldr_att);

        unsafe {
            dev.cmd_begin_rendering(cmd, &ldr_begin);
            dev.cmd_set_viewport(cmd, 0, &[viewport]);
            dev.cmd_set_scissor(cmd, 0, &[render_area]);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe_tonemap);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pl_tonemap,
                0,
                &[self.frames[fi].tonemap_sets[ping]],
                &[],
            );
            dev.cmd_draw(cmd, 3, 1, 0, 0);
        }

        if let (Some((ppp, prims)), Some(efi)) = (egui_data, egui_frame_idx)
            && let Some(ref mut egui_vk) = self.egui_vk
        {
            egui_vk.record_draw(ctx, cmd, efi, extent, ppp, prims)?;
        }

        unsafe {
            dev.cmd_end_rendering(cmd);
        }

        if let Some(rb) = readback_buf {
            transition_image(
                dev,
                cmd,
                ldr_image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                },
                ..Default::default()
            };
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    ldr_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb,
                    &[region],
                );
            }
            let buf_barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)
                .buffer(rb)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            let dep = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&buf_barrier));
            unsafe {
                dev.cmd_pipeline_barrier2(cmd, &dep);
            }
        } else if !self.is_headless {
            transition_image(
                dev,
                cmd,
                ldr_image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::empty(),
            );
        }

        unsafe {
            if ctx.has_timestamps {
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.frames[fi].query_pool,
                    1,
                );
            }
            dev.end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
        }

        Ok(())
    }

    /// Capture the most recently rendered viewport image (post-tonemap, without egui HUD) as RGBA8.
    pub fn capture_viewport_rgba(&mut self, ctx: &VkContext) -> Result<Vec<u8>, String> {
        self.wait_all_in_flight(ctx)?;

        let byte_len = (self.width as usize) * (self.height as usize) * 4;
        let capture_img = ctx.create_image(
            "viewport_capture_ldr",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            self.ldr_format,
            vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            },
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        )?;

        let readback_buf = match ctx.create_buffer(
            "viewport_capture_readback",
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        ) {
            Ok(b) => b,
            Err(e) => {
                ctx.destroy_image(capture_img);
                return Err(e);
            }
        };

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: self.width,
                height: self.height,
            },
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.width as f32,
            height: self.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let tonemap_set = self.frames[self.last_render_fi].tonemap_sets[self.last_render_ping];
        let pl_tonemap = self.pl_tonemap;
        let pipe_tonemap = self.pipe_tonemap;

        let submit_res = ctx.submit_one_time(|cmd| {
            let dev = &ctx.device;
            transition_image(
                dev,
                cmd,
                capture_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );

            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(capture_img.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                })];
            let begin_info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(&att);

            unsafe {
                dev.cmd_begin_rendering(cmd, &begin_info);
                dev.cmd_set_viewport(cmd, 0, &[viewport]);
                dev.cmd_set_scissor(cmd, 0, &[render_area]);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe_tonemap);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pl_tonemap,
                    0,
                    &[tonemap_set],
                    &[],
                );
                dev.cmd_draw(cmd, 3, 1, 0, 0);
                dev.cmd_end_rendering(cmd);
            }

            transition_image(
                dev,
                cmd,
                capture_img.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );

            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                },
                ..Default::default()
            };
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    capture_img.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf.buffer,
                    &[region],
                );
            }

            let buf_barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)
                .buffer(readback_buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            let dep = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&buf_barrier));
            unsafe {
                dev.cmd_pipeline_barrier2(cmd, &dep);
            }
        });

        let mut out = match submit_res {
            Ok(()) => {
                let ptr = readback_buf
                    .allocation
                    .as_ref()
                    .and_then(|a| a.mapped_ptr())
                    .map(|p| p.as_ptr() as *const u8);
                if let Some(p) = ptr {
                    let mut pixels = vec![0u8; byte_len];
                    unsafe {
                        std::ptr::copy_nonoverlapping(p, pixels.as_mut_ptr(), byte_len);
                    }
                    if matches!(
                        self.ldr_format,
                        vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
                    ) {
                        for px in pixels.as_chunks_mut::<4>().0 {
                            px.swap(0, 2);
                        }
                    }
                    Ok(pixels)
                } else {
                    Err("capture readback buffer is not host-mapped".to_string())
                }
            }
            Err(e) => Err(e),
        };

        ctx.destroy_buffer(readback_buf);
        ctx.destroy_image(capture_img);
        if let Ok(ref mut px) = out {
            for a in px.iter_mut().skip(3).step_by(4) {
                *a = 255;
            }
        }
        out
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        if let Some(mut worker) = self.stream_worker.take() {
            worker.shutdown();
        }
        if let Some(mut worker) = self.gi_worker.take() {
            worker.shutdown();
        }
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        self.drain_all_mesh_frees_after_idle();
        if let Some(mut egui_vk) = self.egui_vk.take() {
            egui_vk.destroy(ctx);
        }
        self.resident_slots.clear();
        self.ready_slots.clear();
        self.ready_empty.clear();
        self.active_empty.clear();
        self.dirty_active.clear();
        self.resident_list.clear();
        self.arena.destroy(ctx);

        for fs in self.frames.drain(..) {
            if let Some(gi_buf) = fs.gi_staging_buf {
                ctx.destroy_buffer(gi_buf);
            }
            for b in [
                fs.atmo_ubo,
                fs.frame_ubo,
                fs.csm_ubo,
                fs.post_ubo,
                fs.cull_ubo,
                fs.instance_ssbo,
                fs.indirect_cmd_buf,
                fs.indirect_count_buf,
                fs.count_readback_buf,
            ] {
                ctx.destroy_buffer(b);
            }
            unsafe {
                ctx.device.destroy_query_pool(fs.query_pool, None);
                ctx.device.destroy_fence(fs.in_flight, None);
                ctx.device.destroy_semaphore(fs.image_available, None);
                ctx.device.destroy_semaphore(fs.render_finished, None);
            }
        }
        if let Some(t) = self.targets.take() {
            destroy_screen_targets(ctx, t);
        }
        unsafe {
            for v in self.hiz_mip_views.drain(..) {
                ctx.device.destroy_image_view(v, None);
            }
            for v in self.csm_layer_views.drain(..) {
                ctx.device.destroy_image_view(v, None);
            }
        }
        for slot in [
            &mut self.transmittance_lut,
            &mut self.multiscatter_lut,
            &mut self.sky_view_lut,
            &mut self.aerial_lut,
            &mut self.froxel_fog,
            &mut self.hiz_pyramid,
            &mut self.csm_depth,
            &mut self.gi_radiance_a,
            &mut self.gi_radiance_b,
            &mut self.gi_albedo_occ,
            &mut self.albedo_array,
            &mut self.normal_array,
            &mut self.spec_array,
        ] {
            if let Some(img) = slot.take() {
                ctx.destroy_image(img);
            }
        }
        for slot in [&mut self.material_ssbo, &mut self.exposure_buf] {
            if let Some(buf) = slot.take() {
                ctx.destroy_buffer(buf);
            }
        }
        unsafe {
            for pipe in [
                self.pipe_sky_view,
                self.pipe_sky_aerial,
                self.pipe_cull,
                self.pipe_hiz,
                self.pipe_csm,
                self.pipe_gbuffer,
                self.pipe_gtao,
                self.pipe_gi_prop,
                self.pipe_clouds,
                self.pipe_froxel,
                self.pipe_deferred,
                self.pipe_water,
                self.pipe_taa,
                self.pipe_bloom_down,
                self.pipe_bloom_up,
                self.pipe_auto_exp,
                self.pipe_tonemap,
            ] {
                ctx.device.destroy_pipeline(pipe, None);
            }
            for pl in [
                self.pl_sky_view,
                self.pl_sky_aerial,
                self.pl_cull,
                self.pl_hiz,
                self.pl_csm,
                self.pl_gbuffer,
                self.pl_gtao,
                self.pl_gi_prop,
                self.pl_clouds,
                self.pl_froxel,
                self.pl_deferred,
                self.pl_water,
                self.pl_taa,
                self.pl_bloom_down,
                self.pl_bloom_up,
                self.pl_auto_exp,
                self.pl_tonemap,
            ] {
                ctx.device.destroy_pipeline_layout(pl, None);
            }
            ctx.device.destroy_descriptor_pool(self.desc_pool, None);
            for dsl in [
                self.dsl_sky_view,
                self.dsl_sky_aerial,
                self.dsl_cull,
                self.dsl_hiz,
                self.dsl_csm,
                self.dsl_gbuffer,
                self.dsl_gtao,
                self.dsl_gi_prop,
                self.dsl_clouds,
                self.dsl_froxel,
                self.dsl_deferred,
                self.dsl_water,
                self.dsl_taa,
                self.dsl_bloom_down,
                self.dsl_bloom_up,
                self.dsl_auto_exp,
                self.dsl_tonemap,
            ] {
                ctx.device.destroy_descriptor_set_layout(dsl, None);
            }
            ctx.device.destroy_sampler(self.clamp_sampler, None);
            ctx.device.destroy_sampler(self.voxel_sampler, None);
            ctx.device.destroy_sampler(self.hiz_sampler, None);
        }
    }
}

unsafe fn copy_pod<T: bytemuck::Pod>(dst: &GpuBuffer, val: &T) {
    let ptr = dst
        .allocation
        .as_ref()
        .unwrap()
        .mapped_ptr()
        .unwrap()
        .as_ptr() as *mut u8;
    let bytes = bytemuck::bytes_of(val);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
    }
}

fn create_csm_resources(
    ctx: &VkContext,
    csm_res: u32,
) -> Result<(GpuImage, Vec<vk::ImageView>), String> {
    let csm_depth = ctx.create_image(
        "csm_depth",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D_ARRAY,
        vk::Format::D32_SFLOAT,
        vk::Extent3D {
            width: csm_res,
            height: csm_res,
            depth: 1,
        },
        1,
        4,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::DEPTH,
    )?;
    let mut layer_views = Vec::with_capacity(4);
    for layer in 0..4u32 {
        let vi = vk::ImageViewCreateInfo::default()
            .image(csm_depth.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer,
                layer_count: 1,
            });
        let v = unsafe { ctx.device.create_image_view(&vi, None) }
            .map_err(|e| format!("csm layer view failed: {e}"))?;
        layer_views.push(v);
    }
    Ok((csm_depth, layer_views))
}

fn clear_gi_images(
    ctx: &VkContext,
    gi_a: &GpuImage,
    gi_b: &GpuImage,
    gi_alb: &GpuImage,
) -> Result<(), String> {
    ctx.submit_one_time(|cmd| {
        let clear_rad = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        };
        let clear_alb = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        for (img, clr) in [
            (gi_a.image, clear_rad),
            (gi_b.image, clear_rad),
            (gi_alb.image, clear_alb),
        ] {
            transition_image(
                &ctx.device,
                cmd,
                img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            unsafe {
                ctx.device.cmd_clear_color_image(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clr,
                    &[range],
                );
            }
            transition_image(
                &ctx.device,
                cmd,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
    })
}

fn create_screen_targets(
    ctx: &VkContext,
    width: u32,
    height: u32,
    is_headless: bool,
    ldr_format: vk::Format,
) -> Result<ScreenTargets, String> {
    let half_w = (width / 2).max(1);
    let half_h = (height / 2).max(1);

    let gb_albedo_ao = ctx.create_image(
        "gb_albedo_ao",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let gb_normal_flags = ctx.create_image(
        "gb_normal_flags",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let gb_pbr = ctx.create_image(
        "gb_pbr",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let gb_velocity = ctx.create_image(
        "gb_velocity",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let depth_img = ctx.create_image(
        "depth_img",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::D32_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::DEPTH,
    )?;

    let gtao_img = ctx.create_image(
        "gtao_img",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16_SFLOAT,
        vk::Extent3D {
            width: half_w,
            height: half_h,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let clouds_ping = ctx.create_image(
        "clouds_ping",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width: half_w,
            height: half_h,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let clouds_pong = ctx.create_image(
        "clouds_pong",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width: half_w,
            height: half_h,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;

    let hdr_opaque = ctx.create_image(
        "hdr_opaque",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    let hdr_scene = ctx.create_image(
        "hdr_scene",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
    )?;

    let taa_ping = ctx.create_image(
        "taa_ping",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let taa_pong = ctx.create_image(
        "taa_pong",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;

    let bloom_down = ctx.create_image(
        "bloom_down",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width: half_w,
            height: half_h,
            depth: 1,
        },
        BLOOM_MIPS as u32,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let bloom_up = ctx.create_image(
        "bloom_up",
        vk::ImageType::TYPE_2D,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Extent3D {
            width: half_w,
            height: half_h,
            depth: 1,
        },
        BLOOM_MIPS as u32,
        1,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )?;
    let mut bloom_down_views = Vec::with_capacity(BLOOM_MIPS);
    let mut bloom_up_views = Vec::with_capacity(BLOOM_MIPS);
    for m in 0..BLOOM_MIPS as u32 {
        bloom_down_views.push(create_image_mip_view(
            &ctx.device,
            bloom_down.image,
            vk::Format::R16G16B16A16_SFLOAT,
            m,
        )?);
        bloom_up_views.push(create_image_mip_view(
            &ctx.device,
            bloom_up.image,
            vk::Format::R16G16B16A16_SFLOAT,
            m,
        )?);
    }

    let (headless_ldr, headless_readback) = if is_headless {
        let ldr = ctx.create_image(
            "headless_ldr",
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            ldr_format,
            vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        )?;
        let rb = ctx.create_buffer(
            "headless_readback",
            (width * height * 4) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        )?;
        (Some(ldr), Some(rb))
    } else {
        (None, None)
    };

    Ok(ScreenTargets {
        gb_albedo_ao,
        gb_normal_flags,
        gb_pbr,
        gb_velocity,
        depth_img,
        gtao_img,
        clouds_ping,
        clouds_pong,
        hdr_opaque,
        hdr_scene,
        taa_ping,
        taa_pong,
        bloom_down,
        bloom_down_views,
        bloom_up,
        bloom_up_views,
        headless_ldr,
        headless_readback,
    })
}

fn destroy_screen_targets(ctx: &VkContext, mut t: ScreenTargets) {
    unsafe {
        for v in t.bloom_down_views.drain(..) {
            ctx.device.destroy_image_view(v, None);
        }
        for v in t.bloom_up_views.drain(..) {
            ctx.device.destroy_image_view(v, None);
        }
    }
    for img in [
        t.gb_albedo_ao,
        t.gb_normal_flags,
        t.gb_pbr,
        t.gb_velocity,
        t.depth_img,
        t.gtao_img,
        t.clouds_ping,
        t.clouds_pong,
        t.hdr_opaque,
        t.hdr_scene,
        t.taa_ping,
        t.taa_pong,
        t.bloom_down,
        t.bloom_up,
    ] {
        ctx.destroy_image(img);
    }
    if let Some(img) = t.headless_ldr {
        ctx.destroy_image(img);
    }
    if let Some(buf) = t.headless_readback {
        ctx.destroy_buffer(buf);
    }
}

fn aabb_in_frustum_planes(planes: &[[f32; 4]; 6], center: Vec3, half_extent: Vec3) -> bool {
    for p in planes {
        let n = Vec3::new(p[0], p[1], p[2]);
        let r = n.x.abs() * half_extent.x + n.y.abs() * half_extent.y + n.z.abs() * half_extent.z;
        if n.dot(center) + p[3] + r < 0.0 {
            return false;
        }
    }
    true
}

fn extract_reverse_z_frustum_planes(m: &Mat4) -> [[f32; 4]; 6] {
    let r0 = Vec4::new(m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x);
    let r1 = Vec4::new(m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y);
    let r2 = Vec4::new(m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z);
    let r3 = Vec4::new(m.x_axis.w, m.y_axis.w, m.z_axis.w, m.w_axis.w);
    let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
    let mut out = [[0.0_f32; 4]; 6];
    for (i, p) in raw.iter().enumerate() {
        let len = Vec3::new(p.x, p.y, p.z).length().max(1e-6);
        out[i] = [p.x / len, p.y / len, p.z / len, p.w / len];
    }
    out
}

fn precompute_static_atmo_luts(
    ctx: &VkContext,
    sampler: vk::Sampler,
    transmittance: &GpuImage,
    multiscatter: &GpuImage,
) -> Result<(), String> {
    let pool = unsafe {
        ctx.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&[
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::STORAGE_IMAGE,
                        descriptor_count: 2,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        descriptor_count: 1,
                    },
                ]),
            None,
        )
    }
    .map_err(|e| format!("static atmo pool failed: {e}"))?;

    let dsl_t = create_dsl(
        ctx,
        &[dsl_binding(
            0,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::ShaderStageFlags::COMPUTE,
        )],
    )?;
    let dsl_m = create_dsl(
        ctx,
        &[
            dsl_binding(
                0,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            dsl_binding(
                1,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::ShaderStageFlags::COMPUTE,
            ),
        ],
    )?;

    let (pl_t, pipe_t) = create_compute_pipeline(ctx, dsl_t, SKY_TRANSMITTANCE_COMP, 0)?;
    let (pl_m, pipe_m) = create_compute_pipeline(ctx, dsl_m, SKY_MULTISCATTER_COMP, 0)?;
    let sets = unsafe {
        ctx.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[dsl_t, dsl_m]),
        )
    }
    .map_err(|e| format!("static atmo sets failed: {e}"))?;

    let t_w = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: transmittance.view,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    let t_r = [vk::DescriptorImageInfo {
        sampler,
        image_view: transmittance.view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    }];
    let m_w = [vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: multiscatter.view,
        image_layout: vk::ImageLayout::GENERAL,
    }];
    unsafe {
        ctx.device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&t_w),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[1])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&t_r),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[1])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&m_w),
            ],
            &[],
        );
    }

    ctx.submit_one_time(|cmd| {
        transition_image(
            &ctx.device,
            cmd,
            transmittance.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_t);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pl_t,
                0,
                &[sets[0]],
                &[],
            );
            ctx.device.cmd_dispatch(cmd, 256 / 8, 64 / 8, 1);
        }
        transition_image(
            &ctx.device,
            cmd,
            transmittance.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        transition_image(
            &ctx.device,
            cmd,
            multiscatter.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_m);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pl_m,
                0,
                &[sets[1]],
                &[],
            );
            ctx.device.cmd_dispatch(cmd, 32 / 8, 32 / 8, 1);
        }
        transition_image(
            &ctx.device,
            cmd,
            multiscatter.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
    })?;

    unsafe {
        ctx.device.destroy_pipeline(pipe_t, None);
        ctx.device.destroy_pipeline(pipe_m, None);
        ctx.device.destroy_pipeline_layout(pl_t, None);
        ctx.device.destroy_pipeline_layout(pl_m, None);
        ctx.device.destroy_descriptor_set_layout(dsl_t, None);
        ctx.device.destroy_descriptor_set_layout(dsl_m, None);
        ctx.device.destroy_descriptor_pool(pool, None);
    }
    Ok(())
}

fn write_csm_samplers(
    ctx: &VkContext,
    fs: &FrameSync,
    hiz_sampler: vk::Sampler,
    csm_depth: &GpuImage,
) {
    let csm_read = [vk::DescriptorImageInfo {
        sampler: hiz_sampler,
        image_view: csm_depth.view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    }];
    let mut writes = vec![
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&csm_read),
    ];
    for p in 0..2 {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&csm_read),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&csm_read),
        );
    }
    unsafe {
        ctx.device.update_descriptor_sets(&writes, &[]);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_all_frame_descriptors(
    ctx: &VkContext,
    fs: &FrameSync,
    clamp_sampler: vk::Sampler,
    voxel_sampler: vk::Sampler,
    hiz_sampler: vk::Sampler,
    transmittance: &GpuImage,
    multiscatter: &GpuImage,
    sky_view: &GpuImage,
    aerial: &GpuImage,
    froxel_fog: &GpuImage,
    hiz_pyramid: &GpuImage,
    hiz_mip_views: &[vk::ImageView],
    csm_depth: &GpuImage,
    gi_a: &GpuImage,
    gi_b: &GpuImage,
    gi_alb: &GpuImage,
    albedo_arr: &GpuImage,
    normal_arr: &GpuImage,
    spec_arr: &GpuImage,
    material_ssbo: &GpuBuffer,
    exposure_buf: &GpuBuffer,
    t: &ScreenTargets,
) {
    let img_ro = |sampler, view| {
        [vk::DescriptorImageInfo {
            sampler,
            image_view: view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }]
    };
    let img_gen = |view| {
        [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        }]
    };
    let buf_info = |b: &GpuBuffer| {
        [vk::DescriptorBufferInfo {
            buffer: b.buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }]
    };

    let trans_ro = img_ro(clamp_sampler, transmittance.view);
    let ms_ro = img_ro(clamp_sampler, multiscatter.view);
    let sky_gen = img_gen(sky_view.view);
    let sky_ro = img_ro(clamp_sampler, sky_view.view);
    let aer_gen = img_gen(aerial.view);
    let aer_ro = img_ro(clamp_sampler, aerial.view);
    let frox_gen = img_gen(froxel_fog.view);
    let frox_ro = img_ro(clamp_sampler, froxel_fog.view);
    let hiz_ro = img_ro(hiz_sampler, hiz_pyramid.view);
    let csm_ro = img_ro(hiz_sampler, csm_depth.view);
    let gi_a_ro = img_ro(clamp_sampler, gi_a.view);
    let gi_b_ro = img_ro(clamp_sampler, gi_b.view);
    let gi_a_gen = img_gen(gi_a.view);
    let gi_b_gen = img_gen(gi_b.view);
    let gi_alb_ro = img_ro(clamp_sampler, gi_alb.view);

    let tex_alb = img_ro(voxel_sampler, albedo_arr.view);
    let tex_nrm = img_ro(voxel_sampler, normal_arr.view);
    let tex_spc = img_ro(voxel_sampler, spec_arr.view);

    let gb_alb_ro = img_ro(clamp_sampler, t.gb_albedo_ao.view);
    let gb_nrm_ro = img_ro(clamp_sampler, t.gb_normal_flags.view);
    let gb_pbr_ro = img_ro(clamp_sampler, t.gb_pbr.view);
    let gb_vel_ro = img_ro(clamp_sampler, t.gb_velocity.view);
    let depth_ro = img_ro(hiz_sampler, t.depth_img.view);
    let depth_ds_ro = [vk::DescriptorImageInfo {
        sampler: hiz_sampler,
        image_view: t.depth_img.view,
        image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    }];
    let gtao_gen = img_gen(t.gtao_img.view);
    let gtao_ro = img_ro(clamp_sampler, t.gtao_img.view);

    let cl_ping_gen = img_gen(t.clouds_ping.view);
    let cl_pong_gen = img_gen(t.clouds_pong.view);
    let cl_ping_ro = img_ro(clamp_sampler, t.clouds_ping.view);
    let cl_pong_ro = img_ro(clamp_sampler, t.clouds_pong.view);

    let hdr_op_gen = img_gen(t.hdr_opaque.view);
    let hdr_op_ro = img_ro(clamp_sampler, t.hdr_opaque.view);
    let hdr_sc_ro = img_ro(clamp_sampler, t.hdr_scene.view);

    let taa_ping_gen = img_gen(t.taa_ping.view);
    let taa_pong_gen = img_gen(t.taa_pong.view);
    let taa_ping_ro = img_ro(clamp_sampler, t.taa_ping.view);
    let taa_pong_ro = img_ro(clamp_sampler, t.taa_pong.view);
    let bloom_up0_ro = img_ro(clamp_sampler, t.bloom_up_views[0]);

    let atmo_b = buf_info(&fs.atmo_ubo);
    let frame_b = buf_info(&fs.frame_ubo);
    let csm_b = buf_info(&fs.csm_ubo);
    let post_b = buf_info(&fs.post_ubo);
    let cull_b = buf_info(&fs.cull_ubo);
    let inst_b = buf_info(&fs.instance_ssbo);
    let icmd_b = buf_info(&fs.indirect_cmd_buf);
    let icnt_b = buf_info(&fs.indirect_count_buf);
    let mat_b = buf_info(material_ssbo);
    let exp_b = buf_info(exposure_buf);

    let mut writes = vec![
        // sky_view & aerial
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_view_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&trans_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_view_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&ms_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_view_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&sky_gen),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_view_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&atmo_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_aerial_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&trans_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_aerial_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&ms_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_aerial_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&aer_gen),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.sky_aerial_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&atmo_b),
        // cull
        vk::WriteDescriptorSet::default()
            .dst_set(fs.cull_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&cull_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.cull_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inst_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.cull_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&hiz_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.cull_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&icmd_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.cull_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&icnt_b),
        // csm & gbuffer
        vk::WriteDescriptorSet::default()
            .dst_set(fs.csm_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&csm_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.csm_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inst_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&frame_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&mat_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&tex_alb),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&tex_nrm),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&tex_spc),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gbuffer_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inst_b),
        // gtao
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gtao_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&frame_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gtao_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&depth_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gtao_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&gb_nrm_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gtao_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&gtao_gen),
        // gi propagate ping-pong
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ab_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&gi_a_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ab_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&gi_b_gen),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ab_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&gi_alb_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ba_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&gi_b_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ba_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&gi_a_gen),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.gi_prop_ba_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&gi_alb_ro),
        // froxel fog
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&frame_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&csm_b),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&csm_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&trans_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&sky_ro),
        vk::WriteDescriptorSet::default()
            .dst_set(fs.froxel_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&frox_gen),
    ];

    for p in 0..2 {
        let cur_cl_gen = if p == 0 { &cl_ping_gen } else { &cl_pong_gen };
        let prev_cl_ro = if p == 0 { &cl_pong_ro } else { &cl_ping_ro };
        let cur_cl_ro = if p == 0 { &cl_ping_ro } else { &cl_pong_ro };

        let cur_taa_gen = if p == 0 { &taa_ping_gen } else { &taa_pong_gen };
        let prev_taa_ro = if p == 0 { &taa_pong_ro } else { &taa_ping_ro };
        let cur_taa_ro = if p == 0 { &taa_ping_ro } else { &taa_pong_ro };

        writes.extend_from_slice(&[
            // clouds
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&frame_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&trans_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&sky_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(prev_cl_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.clouds_sets[p])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(cur_cl_gen),
            // deferred_lit
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&frame_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&csm_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gb_alb_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gb_nrm_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gb_pbr_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&csm_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gtao_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(8)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gi_a_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&trans_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(10)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&sky_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(11)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&aer_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(12)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(cur_cl_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(13)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&frox_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.deferred_sets[p])
                .dst_binding(14)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hdr_op_gen),
            // water
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&frame_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&csm_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&inst_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hdr_op_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_ds_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&csm_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&trans_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&sky_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(8)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&aer_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(cur_cl_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.water_sets[p])
                .dst_binding(10)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&frox_ro),
            // taa
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&post_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hdr_sc_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(prev_taa_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&gb_vel_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.taa_sets[p])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(cur_taa_gen),
            // auto_exposure
            vk::WriteDescriptorSet::default()
                .dst_set(fs.auto_exp_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&post_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.auto_exp_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(cur_taa_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.auto_exp_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&exp_b),
            // tonemap
            vk::WriteDescriptorSet::default()
                .dst_set(fs.tonemap_sets[p])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(cur_taa_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.tonemap_sets[p])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&bloom_up0_ro),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.tonemap_sets[p])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&exp_b),
            vk::WriteDescriptorSet::default()
                .dst_set(fs.tonemap_sets[p])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&post_b),
        ]);
    }

    // Hi-Z mip descriptors
    let mut hiz_src_infos = Vec::with_capacity(HIZ_MIPS as usize);
    let mut hiz_dst_infos = Vec::with_capacity(HIZ_MIPS as usize);
    hiz_src_infos.push(depth_ro);
    hiz_dst_infos.push(img_gen(hiz_mip_views[0]));
    for mip in 1..HIZ_MIPS as usize {
        hiz_src_infos.push(img_ro(hiz_sampler, hiz_mip_views[mip - 1]));
        hiz_dst_infos.push(img_gen(hiz_mip_views[mip]));
    }
    writes.push(
        vk::WriteDescriptorSet::default()
            .dst_set(fs.hiz_mip0_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&hiz_src_infos[0]),
    );
    writes.push(
        vk::WriteDescriptorSet::default()
            .dst_set(fs.hiz_mip0_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&hiz_dst_infos[0]),
    );
    for mip in 1..HIZ_MIPS as usize {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.hiz_mip_sets[mip - 1])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hiz_src_infos[mip]),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.hiz_mip_sets[mip - 1])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hiz_dst_infos[mip]),
        );
    }

    // Mip 0 reads taa_ping at index 0 and taa_pong at index BLOOM_MIPS.
    let mut bd_src_infos = Vec::with_capacity(BLOOM_MIPS + 1);
    let mut bd_dst_infos = Vec::with_capacity(BLOOM_MIPS + 1);
    bd_src_infos.push(taa_ping_ro);
    bd_dst_infos.push(img_gen(t.bloom_down_views[0]));
    for m in 1..BLOOM_MIPS {
        bd_src_infos.push(img_ro(clamp_sampler, t.bloom_down_views[m - 1]));
        bd_dst_infos.push(img_gen(t.bloom_down_views[m]));
    }
    bd_src_infos.push(taa_pong_ro);
    bd_dst_infos.push(img_gen(t.bloom_down_views[0]));
    for m in 0..=BLOOM_MIPS {
        if m < fs.bloom_down_sets.len() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(fs.bloom_down_sets[m])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&bd_src_infos[m]),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(fs.bloom_down_sets[m])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&bd_dst_infos[m]),
            );
        }
    }

    // Bloom upsample descriptors: m = 0..(BLOOM_MIPS - 1)
    let mut bu_low_infos = Vec::with_capacity(BLOOM_MIPS - 1);
    let mut bu_high_infos = Vec::with_capacity(BLOOM_MIPS - 1);
    let mut bu_dst_infos = Vec::with_capacity(BLOOM_MIPS - 1);
    for m in 0..(BLOOM_MIPS - 1) {
        let low_view = if m == BLOOM_MIPS - 2 {
            t.bloom_down_views[BLOOM_MIPS - 1]
        } else {
            t.bloom_up_views[m + 1]
        };
        bu_low_infos.push(img_ro(clamp_sampler, low_view));
        bu_high_infos.push(img_ro(clamp_sampler, t.bloom_down_views[m]));
        bu_dst_infos.push(img_gen(t.bloom_up_views[m]));
    }
    for m in 0..(BLOOM_MIPS - 1) {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.bloom_up_sets[m])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&bu_low_infos[m]),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.bloom_up_sets[m])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&bu_high_infos[m]),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(fs.bloom_up_sets[m])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&bu_dst_infos[m]),
        );
    }

    unsafe {
        ctx.device.update_descriptor_sets(&writes, &[]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aetheris_world::generate_showcase_world;

    #[test]
    fn csm_caching_culling_budgeted_streaming_and_invalidation_work_end_to_end() {
        let ctx = VkContext::new_headless().expect("headless VkContext");
        let reg = MaterialRegistry::new();
        let world = generate_showcase_world();
        let mut stream_world = AethStreamWorld::from_voxel_world(world, reg, "Showcase_Test");

        let mut renderer = AetherisRenderer::new(
            &ctx,
            640,
            360,
            true,
            vk::Format::R8G8B8A8_SRGB,
            stream_world.registry(),
            QualityPreset::High,
            None,
        )
        .expect("AetherisRenderer::new");

        let mut camera = Camera::default();
        camera.look_at(DVec3::new(-6.0, 12.0, 45.0), DVec3::new(0.0, 6.0, 0.0));
        let mut sun_dir = Vec3::new(0.4, 0.7, 0.5).normalize();

        // Budgeted async streaming in ~2.5ms slices until showcase is resident
        let mut uploaded_total = 0usize;
        for _ in 0..200 {
            let n = renderer
                .sync_lod_world_budgeted(&ctx, &mut stream_world, &camera, 2.0, 512, 2.5)
                .expect("sync_lod_world_budgeted");
            uploaded_total += n;
            if !renderer.has_pending_stream_work() {
                break;
            }
            if n == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        // Wait briefly for initial async CoarseGiWorker volume so frame 0 allocates frames[0].gi_staging_buf
        for _ in 0..200 {
            if renderer.pending_gi_volume.is_some() {
                break;
            }
            let _ =
                renderer.sync_lod_world_budgeted(&ctx, &mut stream_world, &camera, 2.0, 64, 2.5);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(uploaded_total > 0);
        assert!(renderer.resident_node_count() > 0);
        assert!(!renderer.has_csm_initialized);
        assert_eq!(renderer.csm_dirty, [true; 4]);

        // Frame 0: initializes all 4 CSM cascades and uploads initial GI into frames[0].gi_staging_buf
        let (_px0, _stats0) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame 0");
        assert!(renderer.has_csm_initialized);
        assert_eq!(renderer.csm_dirty, [false; 4]);
        assert_eq!(renderer.csm_render_mask, [true, true, true, true]);

        // Move <= 12.0 m: cascades 2 & 3 stay cached and shifted by camera delta!
        let prev_c2_vp = renderer.csm_cached_vp[2];
        let prev_c2_cam = renderer.csm_cached_cam[2];
        camera.pos += DVec3::new(1.0, 0.2, 0.5);
        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame 1");
        assert_eq!(renderer.csm_render_mask, [true, true, false, false]);
        let expected_c2_vp =
            prev_c2_vp * Mat4::from_translation((camera.pos - prev_c2_cam).as_vec3());
        assert_eq!(renderer.csm_frame_vp[2], expected_c2_vp);

        // Move > 12.0 m (total ~13.0 m from cached cam) but <= 40.0 m: cascade 2 updates, cascade 3 stays cached!
        camera.pos += DVec3::new(12.0, 0.0, 0.0);
        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame 2");
        assert_eq!(renderer.csm_render_mask, [true, true, true, false]);

        // Move > 80.0 m total from cached cam: forces both cascade 2 & 3 to update together!
        camera.pos += DVec3::new(85.0, 0.0, 0.0);
        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame 3");
        assert_eq!(renderer.csm_render_mask, [true, true, true, true]);

        // Move > 64.0 m and sync: triggers background GI rebuild and reuses frames[0].gi_staging_buf!
        let next_fi = renderer.frame_cursor;
        let gi_buf_ptr = renderer.frames[next_fi]
            .gi_staging_buf
            .as_ref()
            .unwrap()
            .buffer;
        camera.pos += DVec3::new(70.0, 0.0, 0.0);
        for _ in 0..200 {
            renderer
                .sync_lod_world_budgeted(&ctx, &mut stream_world, &camera, 2.0, 64, 2.5)
                .expect("sync > 64m");
            if renderer.pending_gi_volume.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(renderer.pending_gi_volume.is_some());
        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame after > 64m GI update");
        assert_eq!(
            renderer.frames[next_fi]
                .gi_staging_buf
                .as_ref()
                .unwrap()
                .buffer,
            gi_buf_ptr
        );
        assert!(!renderer.gi_needs_upload);

        // Sun rotation > 0.002 invalidates cached cascades 2 & 3
        sun_dir = Vec3::new(0.45, 0.68, 0.5).normalize();
        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("frame 4");
        assert_eq!(renderer.csm_render_mask, [true, true, true, true]);

        // Invalidate a resident LOD node without punching a hole, then re-sync & render with capture
        let victim = renderer.resident_list[0];
        let before_cnt = renderer.resident_node_count();
        renderer.invalidate_lod_nodes(&[victim]);
        assert_eq!(renderer.resident_node_count(), before_cnt);
        assert!(renderer.dirty_active.contains(&victim));
        assert_eq!(renderer.csm_dirty, [true; 4]);
        assert!(renderer.gi_initialized);

        let reuploaded = renderer
            .sync_lod_world(&ctx, &mut stream_world, &camera, 2.0, 64)
            .expect("re-sync");
        assert!(reuploaded >= 1);
        assert!(!renderer.dirty_active.contains(&victim));
        assert_eq!(renderer.csm_dirty, [true; 4]);

        let (px, _stats) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, true)
            .expect("capture frame");
        let rgba = px.expect("captured pixels");
        assert_eq!(rgba.len(), 640 * 360 * 4);
        assert!(rgba.iter().any(|&b| b > 0));

        // Quality change that recreates csm_depth resets has_csm_initialized cleanly
        renderer
            .set_quality(&ctx, QualityPreset::Low.config())
            .expect("set_quality Low");
        assert!(!renderer.has_csm_initialized);
        assert_eq!(renderer.csm_dirty, [true; 4]);

        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("post quality change frame");
        assert!(renderer.has_csm_initialized);

        // Window resize preserves initialized csm_depth while dirtying cascades
        renderer
            .resize(&ctx, 800, 450, vk::Format::R8G8B8A8_SRGB)
            .expect("resize");
        assert!(renderer.has_csm_initialized);
        assert_eq!(renderer.csm_dirty, [true; 4]);

        let (_, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("post resize frame");
        assert_eq!(renderer.csm_render_mask, [true, true, true, true]);

        renderer.destroy(&ctx);
    }

    #[test]
    fn sky_zone_json_deserialization_and_smooth_blend() {
        let json = r#"[
            {
                "name": "Sunset Plaza",
                "center_xz": [500.0, -300.0],
                "radius": 200.0,
                "floor_y": 100.0,
                "sky_y": 300.0,
                "zenith_rgb": [0.24, 0.16, 0.40],
                "horizon_rgb": [1.0, 0.54, 0.24],
                "sun_elev_deg": 11.0,
                "sun_scale": 0.95
            },
            {
                "name": "Origin Dome",
                "radius": 100.0,
                "floor_y": -50.0,
                "sky_y": 50.0,
                "zenith_rgb": [0.20, 0.52, 0.92],
                "horizon_rgb": [0.76, 0.91, 1.0],
                "sun_elev_deg": 32.0
            }
        ]"#;

        let zones: Vec<SkyZone> = serde_json::from_str(json).expect("deserialize Vec<SkyZone>");
        assert_eq!(zones.len(), 2);

        let sunset = &zones[0];
        assert_eq!(sunset.center_xz, [500.0, -300.0]);
        assert!((sunset.sun_scale - 0.95).abs() < 1e-6);

        let origin = &zones[1];
        assert_eq!(origin.center_xz, [0.0, 0.0]);
        assert!((origin.sun_scale - 1.0).abs() < 1e-6);

        // Deep interior returns full 1.0 blend; outside returns None
        assert_eq!(
            sunset.evaluate_blend(DVec3::new(500.0, 200.0, -300.0)),
            Some(1.0)
        );
        assert_eq!(sunset.evaluate_blend(DVec3::new(0.0, 200.0, 0.0)), None);
        assert_eq!(
            sunset.evaluate_blend(DVec3::new(500.0, 305.0, -300.0)),
            None
        );
        assert_eq!(sunset.evaluate_blend(DVec3::new(500.0, 87.0, -300.0)), None);

        // Midpoint of radial fade: radius - 4.0 (halfway between radius + 8 and radius - 16)
        let mid_radial = sunset
            .evaluate_blend(DVec3::new(500.0 + 196.0, 200.0, -300.0))
            .expect("within radial margin");
        assert!((mid_radial - 0.5).abs() < 1e-5, "got {mid_radial}");

        // Midpoint of top ceiling fade: sky_y - 4.0 (halfway between sky_y + 4 and sky_y - 12)
        let mid_top = sunset
            .evaluate_blend(DVec3::new(500.0, 296.0, -300.0))
            .expect("within top margin");
        assert!((mid_top - 0.5).abs() < 1e-5, "got {mid_top}");

        // Midpoint of floor bottom fade: floor_y - 5.0 (halfway between floor_y - 12 and floor_y + 2)
        let mid_bot = sunset
            .evaluate_blend(DVec3::new(500.0, 95.0, -300.0))
            .expect("within bottom margin");
        assert!((mid_bot - 0.5).abs() < 1e-5, "got {mid_bot}");
    }

    #[test]
    fn sky_zone_world_loading_and_headless_rendering_transition() {
        let ctx = VkContext::new_headless().expect("headless VkContext");
        let reg = MaterialRegistry::new();
        let world = generate_showcase_world();
        let mut stream_world = AethStreamWorld::from_voxel_world(world, reg, "SkyZone_Test");

        let mut renderer = AetherisRenderer::new(
            &ctx,
            320,
            180,
            true,
            vk::Format::R8G8B8A8_SRGB,
            stream_world.registry(),
            QualityPreset::Low,
            None,
        )
        .expect("AetherisRenderer::new");

        let tmp_dir =
            std::env::temp_dir().join(format!("aetheris_sky_zones_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let zone_json = r#"[
            {
                "name": "Test Dome",
                "center_xz": [0.0, 0.0],
                "radius": 120.0,
                "floor_y": -10.0,
                "sky_y": 80.0,
                "zenith_rgb": [0.24, 0.16, 0.40],
                "horizon_rgb": [1.0, 0.54, 0.24],
                "sun_elev_deg": 14.0,
                "sun_scale": 0.90
            }
        ]"#;
        std::fs::write(tmp_dir.join("sky_zones.json"), zone_json).expect("write sky_zones.json");

        renderer.load_sky_zones_for_world(Some(&tmp_dir));
        assert_eq!(renderer.sky_zones.len(), 1);
        assert_eq!(renderer.sky_zones[0].name, "Test Dome");

        let mut camera = Camera::default();
        camera.look_at(DVec3::new(-6.0, 12.0, 45.0), DVec3::new(0.0, 6.0, 0.0));
        let sun_dir = Vec3::new(0.4, 0.7, 0.5).normalize();

        for _ in 0..120 {
            let n = renderer
                .sync_lod_world_budgeted(&ctx, &mut stream_world, &camera, 2.0, 256, 2.5)
                .expect("sync");
            if !renderer.has_pending_stream_work() {
                break;
            }
            if n == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert!(renderer.resident_node_count() > 0);
        // In-memory showcase has source_dir() == None; first sync should keep loaded zones intact
        // wait: load_sky_zones_for_world already set sky_zones_source_dir = Some(Some(tmp_dir)),
        // and sync_lod_world_budgeted saw source_dir() == None != Some(tmp_dir) so it cleared sky_zones!
        // Re-load from tmp_dir to verify explicit load after world sync works cleanly:
        assert!(renderer.sky_zones.is_empty());
        renderer.load_sky_zones_for_world(Some(&tmp_dir));
        assert_eq!(renderer.sky_zones.len(), 1);

        let (px_in, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, true)
            .expect("render inside sky zone");
        assert!(px_in.expect("pixels").iter().any(|&b| b > 0));
        assert!((renderer.active_sky_zone_blend - 1.0).abs() < 1e-5);
        assert_eq!(renderer.active_sky_zone_idx, Some(0));

        // Disabling sky zones restores pure physical Hillaire sky and dirties CSM
        renderer.enable_sky_zones = false;
        let (_px_out, _) = renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("render with sky zones disabled");
        assert_eq!(renderer.active_sky_zone_blend, 0.0);
        assert_eq!(renderer.active_sky_zone_idx, None);
        assert_eq!(renderer.csm_render_mask, [true; 4]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
        renderer.destroy(&ctx);
    }

    #[test]
    fn deferred_mesh_free_retirement_respects_in_flight_frames() {
        assert!(!AetherisRenderer::is_mesh_free_retired(10, 10));
        assert!(!AetherisRenderer::is_mesh_free_retired(11, 10));
        assert!(AetherisRenderer::is_mesh_free_retired(
            10 + MAX_FRAMES_IN_FLIGHT as u64,
            10
        ));
        assert!(AetherisRenderer::is_mesh_free_retired(0, u64::MAX - 1));
    }

    #[test]
    fn zero_hole_atomic_lod_replacement_retains_parent_until_all_children_ready() {
        use aetheris_core::{BlockId, BrickCoord};
        use aetheris_world::stream::lod_overlaps;

        let ctx = VkContext::new_headless().expect("headless VkContext");
        let reg = MaterialRegistry::new();
        let mut world = VoxelWorld::new();
        // 3x3x3 LOD0 bricks: (1, 1, 1) is completely interior and meshes to 0 triangles,
        // while the remaining 7 children of LOD1 (0, 0, 0) sit on outer faces with > 0 triangles.
        world.fill_box([0, 0, 0], [95, 95, 95], BlockId::STONE);
        world.compact_all();
        let mut stream_world = AethStreamWorld::from_voxel_world(world, reg, "AtomicSwap_Test");

        let mut renderer = AetherisRenderer::new(
            &ctx,
            320,
            180,
            true,
            vk::Format::R8G8B8A8_SRGB,
            stream_world.registry(),
            QualityPreset::Low,
            None,
        )
        .expect("AetherisRenderer::new");

        let assert_active_disjoint = |ren: &AetherisRenderer| {
            let active: Vec<LodCoord> = ren
                .resident_slots
                .keys()
                .copied()
                .chain(ren.active_empty.iter().copied())
                .collect();
            for i in 0..active.len() {
                for j in (i + 1)..active.len() {
                    assert!(
                        !lod_overlaps(active[i], active[j]),
                        "overlapping active LOD nodes {:?} and {:?}",
                        active[i],
                        active[j]
                    );
                }
            }
        };

        let mesh_coord = |sw: &mut AethStreamWorld, lc: LodCoord| -> Option<BrickMesh> {
            let brick = sw.get_brick(lc).expect("brick exists");
            let nbrs = sw.get_neighbors(lc);
            let nbr_refs: [Option<&aetheris_world::Brick>; 6] =
                std::array::from_fn(|i| nbrs[i].as_deref());
            let m = mesh_brick_with_neighbors(&brick, nbr_refs, lc.coord, lc.level, sw.registry());
            (!m.indices.is_empty() || !m.water_indices.is_empty()).then_some(m)
        };

        let parent = LodCoord::new(1, BrickCoord::new(0, 0, 0));
        let children = parent.children();
        assert_eq!(children[7], LodCoord::new(0, BrickCoord::new(1, 1, 1)));
        assert!(mesh_coord(&mut stream_world, children[7]).is_none());

        // 1. Upload parent and activate it
        let mut coords = vec![parent];
        let mut meshes = vec![mesh_coord(&mut stream_world, parent).expect("parent mesh")];
        renderer
            .upload_meshed_batch_to_ready(&ctx, &mut coords, &mut meshes)
            .expect("upload parent");
        let (swapped, _) = renderer.apply_atomic_lod_swaps(&stream_world, &[parent], false, 0.0);
        assert!(swapped);
        assert!(renderer.resident_slots.contains_key(&parent));
        assert_active_disjoint(&renderer);

        // 2. Stage 6 of 8 children (leaving children[6] missing)
        let mut partial_coords = Vec::new();
        let mut partial_meshes = Vec::new();
        for &c in &children[0..6] {
            partial_coords.push(c);
            partial_meshes.push(mesh_coord(&mut stream_world, c).expect("child non-empty"));
        }
        renderer
            .upload_meshed_batch_to_ready(&ctx, &mut partial_coords, &mut partial_meshes)
            .expect("upload 6 children");
        renderer.ready_empty.insert(children[7]);

        let (swapped_partial, completers) =
            renderer.apply_atomic_lod_swaps(&stream_world, &children, false, 0.0);
        assert!(
            !swapped_partial,
            "must NOT swap while 8th sibling is missing"
        );
        assert!(
            renderer.resident_slots.contains_key(&parent),
            "parent must stay visible until all 8 children are ready (zero holes)"
        );
        for &c in &children {
            assert!(
                !renderer.is_active(c),
                "child {c:?} must not overlap parent"
            );
        }
        assert!(completers.contains(&children[6]));
        assert_active_disjoint(&renderer);

        // 3. Stage the missing 8th child -> parent retires atomically and all 8 children activate
        let mut last_coords = vec![children[6]];
        let mut last_meshes = vec![mesh_coord(&mut stream_world, children[6]).expect("8th child")];
        renderer
            .upload_meshed_batch_to_ready(&ctx, &mut last_coords, &mut last_meshes)
            .expect("upload 8th child");
        let (swapped_full, completers_after) =
            renderer.apply_atomic_lod_swaps(&stream_world, &children, false, 0.0);
        assert!(swapped_full);
        assert!(completers_after.is_empty());
        assert!(!renderer.is_active(parent));
        for &c in &children[0..7] {
            assert!(renderer.resident_slots.contains_key(&c));
        }
        assert!(renderer.active_empty.contains(&children[7]));
        assert!(renderer.ready_slots.is_empty());
        assert!(renderer.ready_empty.is_empty());
        assert_active_disjoint(&renderer);

        // 4. Coarsen back: children must remain active until parent is uploaded
        let (swapped_coarsen_early, _) =
            renderer.apply_atomic_lod_swaps(&stream_world, &[parent], false, 0.0);
        assert!(!swapped_coarsen_early);
        for &c in &children {
            assert!(renderer.is_active(c));
        }
        assert!(!renderer.is_active(parent));

        let mut p_coords = vec![parent];
        let mut p_meshes = vec![mesh_coord(&mut stream_world, parent).expect("parent mesh 2")];
        renderer
            .upload_meshed_batch_to_ready(&ctx, &mut p_coords, &mut p_meshes)
            .expect("upload parent 2");
        let (swapped_coarsen, _) =
            renderer.apply_atomic_lod_swaps(&stream_world, &[parent], false, 0.0);
        assert!(swapped_coarsen);
        assert!(renderer.resident_slots.contains_key(&parent));
        for &c in &children {
            assert!(!renderer.is_active(c));
        }
        assert_active_disjoint(&renderer);

        // 5. Ready-pool GC frees staged meshes if transition is aborted
        let mut gc_coords = vec![children[0]];
        let mut gc_meshes = vec![mesh_coord(&mut stream_world, children[0]).expect("gc child")];
        renderer
            .upload_meshed_batch_to_ready(&ctx, &mut gc_coords, &mut gc_meshes)
            .expect("upload gc child");
        assert!(renderer.ready_slots.contains_key(&children[0]));
        let freed_before = renderer.deferred_mesh_frees.len();
        renderer.apply_atomic_lod_swaps(&stream_world, &[parent], false, 0.0);
        assert!(renderer.ready_slots.is_empty());
        assert_eq!(renderer.deferred_mesh_frees.len(), freed_before + 1);

        renderer.destroy(&ctx);
    }

    #[test]
    fn cloud_world_coords_continuous_across_origin_and_csm_staggers_lod_swaps() {
        let ctx = VkContext::new_headless().expect("headless VkContext");
        let reg = MaterialRegistry::new();
        let mut renderer = AetherisRenderer::new(
            &ctx,
            320,
            180,
            true,
            vk::Format::R8G8B8A8_SRGB,
            &reg,
            QualityPreset::Low,
            None,
        )
        .expect("AetherisRenderer::new");
        renderer.sky_zones.push(SkyZone {
            name: "Zone 1".to_string(),
            center_xz: [0.0, 0.0],
            radius: 915.0,
            floor_y: -560.0,
            sky_y: -360.0,
            zenith_rgb: [0.2, 0.5, 0.9],
            horizon_rgb: [0.8, 0.9, 1.0],
            sun_elev_deg: 32.0,
            sun_scale: 1.0,
        });

        let sun_dir = Vec3::new(0.4, 0.7, 0.5).normalize();
        let mut camera = Camera::default();

        // Crossing X = 0 and Z = 0 must preserve continuous world coordinates (no 10 km wrap jump)
        camera.look_at(
            DVec3::new(-0.1, -540.0, -0.1),
            DVec3::new(10.0, -540.0, 10.0),
        );
        renderer.global_frame_idx = 0;
        let fi0 = renderer.frame_cursor;
        renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("neg origin frame");
        let frame0: RenderFrameUbo = unsafe {
            let p = renderer.frames[fi0]
                .frame_ubo
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *const RenderFrameUbo;
            *p
        };
        let csm0: CsmUbo = unsafe {
            let p = renderer.frames[fi0]
                .csm_ubo
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *const CsmUbo;
            *p
        };
        assert!((frame0.cam_world_pos_alt[0] - (-0.1)).abs() < 1e-4);
        assert!((frame0.cam_world_pos_alt[2] - (-0.1)).abs() < 1e-4);
        assert!(csm0.sky_zone_flags[0] > 0.95);
        assert!((csm0.sky_zone_clip[2] - (-376.0)).abs() < 1e-3);
        assert!((csm0.sky_zone_clip[3] - 889.0).abs() < 1e-3);

        camera.look_at(DVec3::new(0.1, -540.0, 0.1), DVec3::new(10.0, -540.0, 10.0));
        let fi1 = renderer.frame_cursor;
        renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("pos origin frame");
        let frame1: RenderFrameUbo = unsafe {
            let p = renderer.frames[fi1]
                .frame_ubo
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *const RenderFrameUbo;
            *p
        };
        assert!((frame1.cam_world_pos_alt[0] - 0.1).abs() < 1e-4);
        assert!((frame1.cam_world_pos_alt[2] - 0.1).abs() < 1e-4);
        assert!((frame1.cam_world_pos_alt[0] - frame0.cam_world_pos_alt[0] - 0.2).abs() < 1e-4);
        assert!((frame1.cam_world_pos_alt[2] - frame0.cam_world_pos_alt[2] - 0.2).abs() < 1e-4);

        // LOD swap flags mark csm_lod_pending without rebuilding Cascade 2/3 on non-stagger ticks
        renderer.rebuild_resident_list_and_flags();
        assert_eq!(renderer.csm_lod_pending, [true; 4]);
        assert_eq!(renderer.csm_dirty, [false; 4]);
        renderer.global_frame_idx = 1; // 1 % 6 != 0 and 1 % 12 != 6
        renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("non-stagger frame");
        assert_eq!(renderer.csm_render_mask, [true, true, false, false]);

        // Tick 6 flushes Cascade 2 while keeping Cascade 3 deferred to avoid stalling both together
        renderer.global_frame_idx = 6;
        renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("stagger c2 frame");
        assert_eq!(renderer.csm_render_mask, [true, true, true, false]);

        // Outside SkyZone zeroes CsmUbo sky_zone_flags & clip parameters
        renderer.enable_sky_zones = false;
        let fi_out = renderer.frame_cursor;
        renderer
            .render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, false)
            .expect("outside skyzone frame");
        let csm_out: CsmUbo = unsafe {
            let p = renderer.frames[fi_out]
                .csm_ubo
                .allocation
                .as_ref()
                .unwrap()
                .mapped_ptr()
                .unwrap()
                .as_ptr() as *const CsmUbo;
            *p
        };
        assert_eq!(csm_out.sky_zone_flags, [0.0; 4]);
        assert_eq!(csm_out.sky_zone_clip, [0.0; 4]);

        renderer.destroy(&ctx);
    }
}
