//! Headless newline-delimited JSON-RPC 2.0 Agent API over stdin/stdout or TCP.

use crate::interactive::sun_dir_from_angles;
use crate::{compute_frame_timing_stats, save_png};
use aetheris_core::{
    BlockId, Camera, QualityConfig, QualityPreset, TelemetrySnapshot, bytes_to_mib,
    read_process_rss_bytes,
};
use aetheris_vk::{AetherisRenderer, FrameGpuStats, VkContext, vk};
use aetheris_world::{AethStreamWorld, EditAction, EditHistory, raycast_voxel};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, ToSocketAddrs};
use std::path::Path;
use std::time::Instant;

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_FILL_BOX_BLOCKS: i128 = 1_000_000;
const MAX_READ_REGION_BLOCKS: i128 = 65_536;

/// Mutable non-GPU engine state controlled by JSON-RPC commands.
pub struct RpcState {
    pub world: AethStreamWorld,
    pub camera: Camera,
    pub edit_history: EditHistory,
    pub width: u32,
    pub height: u32,
    pub preset: QualityPreset,
    pub quality: QualityConfig,
    pub manual_exposure: Option<f32>,
    pub sun_elev: f32,
    pub sun_azim: f32,
    pub sse: f32,
    pub enable_hiz: bool,
    pub gpu_name: String,
    pub last_telemetry: TelemetrySnapshot,
    pub shutdown_requested: bool,
}

impl RpcState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        world: AethStreamWorld,
        camera: Camera,
        width: u32,
        height: u32,
        preset: QualityPreset,
        quality: QualityConfig,
        manual_exposure: Option<f32>,
        sun_elev: f32,
        sun_azim: f32,
        sse: f32,
        enable_hiz: bool,
        gpu_name: String,
    ) -> Self {
        let cache_mib = bytes_to_mib(world.brick_cache_ram_bytes() as u64);
        let bricks_loaded = world.manifest().lod_counts[0];
        let last_telemetry = TelemetrySnapshot {
            gpu_name: gpu_name.clone(),
            resolution: [width, height],
            rss_mib: bytes_to_mib(read_process_rss_bytes()),
            world_ram_mib: cache_mib,
            brick_cache_ram_mib: cache_mib,
            bricks_loaded,
            camera_pos: camera.pos.to_array(),
            sun_elevation_deg: sun_elev,
            sun_azimuth_deg: sun_azim,
            ..Default::default()
        };
        Self {
            world,
            camera,
            edit_history: EditHistory::new(256),
            width,
            height,
            preset,
            quality,
            manual_exposure,
            sun_elev,
            sun_azim,
            sse,
            enable_hiz,
            gpu_name,
            last_telemetry,
            shutdown_requested: false,
        }
    }

    fn refresh_live_metrics(&mut self, resident_nodes: Option<usize>) {
        let cache_mib = bytes_to_mib(self.world.brick_cache_ram_bytes() as u64);
        self.last_telemetry.gpu_name = self.gpu_name.clone();
        self.last_telemetry.resolution = [self.width, self.height];
        self.last_telemetry.rss_mib = bytes_to_mib(read_process_rss_bytes());
        self.last_telemetry.brick_cache_ram_mib = cache_mib;
        self.last_telemetry.world_ram_mib = cache_mib;
        self.last_telemetry.bricks_loaded = self.world.manifest().lod_counts[0];
        self.last_telemetry.camera_pos = self.camera.pos.to_array();
        self.last_telemetry.sun_elevation_deg = self.sun_elev;
        self.last_telemetry.sun_azimuth_deg = self.sun_azim;
        if let Some(nodes) = resident_nodes {
            self.last_telemetry.lod_nodes_resident = nodes;
        }
    }
}

/// Optional GPU backend hook so world/RPC unit tests run cleanly without Vulkan.
pub trait RpcRenderBackend {
    fn resident_node_count(&self) -> usize;
    fn apply_quality(
        &mut self,
        quality: QualityConfig,
        manual_exposure: Option<f32>,
    ) -> Result<(), String>;
    fn render_screenshot(
        &mut self,
        state: &mut RpcState,
        path: &Path,
        frames: u32,
        sse: f32,
    ) -> Result<TelemetrySnapshot, String>;
}

struct VkRpcBackend {
    ctx: VkContext,
    renderer: AetherisRenderer,
}

impl VkRpcBackend {
    #[allow(clippy::too_many_arguments)]
    fn new(
        world: &mut AethStreamWorld,
        camera: &Camera,
        width: u32,
        height: u32,
        preset: QualityPreset,
        quality: QualityConfig,
        manual_exposure: Option<f32>,
        resource_pack: Option<&Path>,
        gpu_filter: Option<&str>,
        sse: f32,
        enable_hiz: bool,
    ) -> Result<Self, String> {
        let ctx = VkContext::new_headless_with_gpu(gpu_filter)?;
        let mut renderer = AetherisRenderer::new(
            &ctx,
            width,
            height,
            true,
            vk::Format::R8G8B8A8_SRGB,
            world.registry(),
            preset,
            resource_pack,
        )?;
        renderer.enable_hiz = enable_hiz;
        renderer.set_quality(&ctx, quality)?;
        if let Some(exp) = manual_exposure {
            renderer.manual_exposure = exp;
        }
        renderer.sync_lod_world(&ctx, world, camera, sse, usize::MAX)?;
        Ok(Self { ctx, renderer })
    }

    fn destroy(mut self) {
        self.renderer.destroy(&self.ctx);
        drop(self.ctx);
    }
}

impl RpcRenderBackend for VkRpcBackend {
    fn resident_node_count(&self) -> usize {
        self.renderer.resident_node_count()
    }

    fn apply_quality(
        &mut self,
        quality: QualityConfig,
        manual_exposure: Option<f32>,
    ) -> Result<(), String> {
        self.renderer.set_quality(&self.ctx, quality)?;
        if let Some(exp) = manual_exposure {
            self.renderer.manual_exposure = exp;
        }
        Ok(())
    }

    fn render_screenshot(
        &mut self,
        state: &mut RpcState,
        path: &Path,
        frames: u32,
        sse: f32,
    ) -> Result<TelemetrySnapshot, String> {
        if state.world.has_dirty_nodes() {
            let dirty = state.world.take_dirty_nodes();
            self.renderer.invalidate_lod_nodes(&dirty);
        }
        self.renderer.enable_hiz = state.enable_hiz;
        self.renderer.sync_lod_world(
            &self.ctx,
            &mut state.world,
            &state.camera,
            sse,
            usize::MAX,
        )?;

        let sun_dir = sun_dir_from_angles(state.sun_elev, state.sun_azim);
        let total_frames = frames.max(2);
        let mut steady_start = Instant::now();
        let mut frame_times_ms = Vec::with_capacity((total_frames - 1) as usize);
        let mut gpu_ms_acc = 0.0_f64;
        let mut gpu_ms_samples = 0_u64;
        let mut final_pixels = None;
        let mut final_stats = FrameGpuStats::default();

        for i in 0..total_frames {
            let frame_t0 = Instant::now();
            if i == 1 {
                steady_start = frame_t0;
            }
            let is_last = i + 1 == total_frames;
            let (pixels, stats) = self.renderer.render_frame_headless(
                &self.ctx,
                &state.camera,
                sun_dir,
                1.0 / 60.0,
                is_last,
            )?;
            let elapsed_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;
            if i >= 1 {
                frame_times_ms.push(elapsed_ms);
            }
            if i >= 2 && stats.gpu_frame_ms > 0.0 {
                gpu_ms_acc += stats.gpu_frame_ms;
                gpu_ms_samples += 1;
            }
            if is_last {
                final_pixels = pixels;
                final_stats = stats;
            }
        }

        let rgba = final_pixels.ok_or_else(|| "missing headless readback pixels".to_string())?;
        save_png(path, state.width, state.height, &rgba)?;

        let steady_elapsed = steady_start.elapsed().as_secs_f64().max(1e-6);
        let measured_frames = (total_frames - 1) as f64;
        let timing = compute_frame_timing_stats(&frame_times_ms);
        let fps = measured_frames / steady_elapsed;
        let avg_gpu_ms = if gpu_ms_samples > 0 {
            gpu_ms_acc / gpu_ms_samples as f64
        } else {
            final_stats.gpu_frame_ms
        };

        let cache_mib = bytes_to_mib(state.world.brick_cache_ram_bytes() as u64);
        let snapshot = TelemetrySnapshot {
            gpu_name: self.ctx.gpu_name.clone(),
            resolution: [state.width, state.height],
            frames_rendered: total_frames as u64,
            fps,
            frame_time_ms: timing.avg_ms,
            gpu_frame_ms: avg_gpu_ms,
            rss_mib: bytes_to_mib(read_process_rss_bytes()),
            world_ram_mib: cache_mib,
            brick_cache_ram_mib: cache_mib,
            vram_allocated_mib: bytes_to_mib(final_stats.vram.allocator_used_bytes),
            vram_mega_buffer_mib: final_stats.vram_mega_buffer_mib,
            vram_driver_usage_mib: bytes_to_mib(final_stats.vram.driver_usage_bytes),
            vram_driver_budget_mib: bytes_to_mib(final_stats.vram.driver_budget_bytes),
            bricks_loaded: state.world.manifest().lod_counts[0],
            bricks_uniform: 0,
            bricks_paletted: 0,
            lod_nodes_resident: self.renderer.resident_node_count(),
            gpu_meshes_total: final_stats.gpu_meshes_total,
            gpu_meshes_visible: final_stats.gpu_meshes_visible,
            gpu_meshes_culled: final_stats.gpu_meshes_culled,
            triangles: final_stats.triangles,
            draw_calls: final_stats.draw_calls,
            camera_pos: state.camera.pos.to_array(),
            sun_elevation_deg: state.sun_elev,
            sun_azimuth_deg: state.sun_azim,
        };
        state.last_telemetry = snapshot.clone();
        Ok(snapshot)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_rpc_stdio(
    mut world: AethStreamWorld,
    camera: Camera,
    width: u32,
    height: u32,
    preset: QualityPreset,
    quality: QualityConfig,
    manual_exposure: Option<f32>,
    resource_pack: Option<&Path>,
    gpu_filter: Option<&str>,
    sun_elev: f32,
    sun_azim: f32,
    sse: f32,
    enable_hiz: bool,
) -> Result<(), String> {
    let mut backend = VkRpcBackend::new(
        &mut world,
        &camera,
        width,
        height,
        preset,
        quality,
        manual_exposure,
        resource_pack,
        gpu_filter,
        sse,
        enable_hiz,
    )?;
    let mut state = RpcState::new(
        world,
        camera,
        width,
        height,
        preset,
        quality,
        manual_exposure,
        sun_elev,
        sun_azim,
        sse,
        enable_hiz,
        backend.ctx.gpu_name.clone(),
    );
    state.refresh_live_metrics(Some(backend.resident_node_count()));

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());

    serve_line_stream(&mut reader, &mut writer, &mut state, Some(&mut backend))?;
    backend.destroy();
    Ok(())
}

fn bind_loopback(addr: &str) -> Result<TcpListener, String> {
    let addresses: Vec<_> = addr.to_socket_addrs().map_err(|e| e.to_string())?.collect();
    if addresses.is_empty() || addresses.iter().any(|a| !a.ip().is_loopback()) {
        return Err("RPC TCP requires a loopback address, e.g. 127.0.0.1:7878".into());
    }
    TcpListener::bind(addresses.as_slice()).map_err(|e| format!("bind {addr}: {e}"))
}

#[allow(clippy::too_many_arguments)]
pub fn run_rpc_tcp(
    addr: &str,
    mut world: AethStreamWorld,
    camera: Camera,
    width: u32,
    height: u32,
    preset: QualityPreset,
    quality: QualityConfig,
    manual_exposure: Option<f32>,
    resource_pack: Option<&Path>,
    gpu_filter: Option<&str>,
    sun_elev: f32,
    sun_azim: f32,
    sse: f32,
    enable_hiz: bool,
) -> Result<(), String> {
    let listener = bind_loopback(addr)?;
    let mut backend = VkRpcBackend::new(
        &mut world,
        &camera,
        width,
        height,
        preset,
        quality,
        manual_exposure,
        resource_pack,
        gpu_filter,
        sse,
        enable_hiz,
    )?;
    let mut state = RpcState::new(
        world,
        camera,
        width,
        height,
        preset,
        quality,
        manual_exposure,
        sun_elev,
        sun_azim,
        sse,
        enable_hiz,
        backend.ctx.gpu_name.clone(),
    );
    state.refresh_live_metrics(Some(backend.resident_node_count()));
    eprintln!("Aetheris JSON-RPC 2.0 TCP server listening on {addr}");

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("RPC TCP accept error: {e}");
                continue;
            }
        };
        let read_stream = stream
            .try_clone()
            .map_err(|e| format!("TcpStream::try_clone failed: {e}"))?;
        let mut reader = BufReader::new(read_stream);
        let mut writer = BufWriter::new(stream);

        if let Err(e) = serve_line_stream(&mut reader, &mut writer, &mut state, Some(&mut backend))
        {
            eprintln!("RPC TCP client session error: {e}");
        }
        if state.shutdown_requested {
            break;
        }
    }

    backend.destroy();
    Ok(())
}

fn serve_line_stream<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    state: &mut RpcState,
    mut backend: Option<&mut dyn RpcRenderBackend>,
) -> Result<(), String> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader
            .by_ref()
            .take(MAX_REQUEST_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("RPC read failed: {e}"))?;
        if n == 0 {
            break;
        }
        let response = if n > MAX_REQUEST_BYTES {
            if !line.ends_with(b"\n") {
                reader.skip_until(b'\n').map_err(|e| e.to_string())?;
            }
            err_response(Value::Null, -32600, "request exceeds 1 MiB")
        } else if let Ok(text) = std::str::from_utf8(&line) {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            match backend {
                Some(ref mut b) => handle_json_rpc_line(state, Some(*b), trimmed),
                None => handle_json_rpc_line(state, None, trimmed),
            }
        } else {
            err_response(Value::Null, -32700, "invalid UTF-8")
        };
        writer
            .write_all(response.as_bytes())
            .and_then(|_| writer.write_all(b"\n"))
            .and_then(|_| writer.flush())
            .map_err(|e| format!("RPC write failed: {e}"))?;

        if state.shutdown_requested {
            break;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct RpcRequest {
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Value,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Serialize)]
struct RpcError {
    code: i64,
    message: String,
}

fn ok_response(id: Value, result: Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
    .to_string()
}

fn err_response(id: Value, code: i64, message: impl Into<String>) -> String {
    let err = RpcError {
        code,
        message: message.into(),
    };
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": err,
    })
    .to_string()
}

/// Parse and execute a single JSON-RPC 2.0 request line, returning serialized JSON response.
pub fn handle_json_rpc_line(
    state: &mut RpcState,
    backend: Option<&mut dyn RpcRenderBackend>,
    line: &str,
) -> String {
    let req: RpcRequest = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => return err_response(Value::Null, -32700, format!("Parse error: {e}")),
    };

    if req.jsonrpc.as_deref() != Some("2.0") {
        return err_response(req.id, -32600, "Invalid Request: expected jsonrpc \"2.0\"");
    }

    let params = if req.params.is_null() {
        json!({})
    } else {
        req.params
    };

    match dispatch_method(state, backend, &req.method, params) {
        Ok(result) => ok_response(req.id, result),
        Err((code, msg)) => err_response(req.id, code, msg),
    }
}

type RpcResult = Result<Value, (i64, String)>;

fn invalid_params(msg: impl Into<String>) -> (i64, String) {
    (-32602, msg.into())
}

fn parse_params<T: for<'de> Deserialize<'de>>(params: Value) -> Result<T, (i64, String)> {
    serde_json::from_value(params).map_err(|e| invalid_params(format!("Invalid params: {e}")))
}

fn resolve_block_value(world: &AethStreamWorld, v: &Value) -> Result<BlockId, (i64, String)> {
    let spec = match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                return Err(invalid_params("block number must be an unsigned integer"));
            }
        }
        _ => return Err(invalid_params("block must be a string name or integer ID")),
    };
    world
        .resolve_block_id(&spec)
        .ok_or_else(|| invalid_params(format!("Unknown block '{spec}'")))
}

fn output_path<'a>(name: &'a str, ext: &str) -> Result<&'a Path, (i64, String)> {
    let path = Path::new(name);
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case(ext))
    {
        return Err(invalid_params(format!("expected a .{ext} output path")));
    }
    Ok(path)
}

fn validate_block_pos([x, y, z]: [i64; 3]) -> Result<(), (i64, String)> {
    aetheris_core::split_block_coord(x, y, z)
        .map(|_| ())
        .ok_or_else(|| invalid_params("coordinate outside the i32 brick grid"))
}

fn dispatch_method(
    state: &mut RpcState,
    backend: Option<&mut dyn RpcRenderBackend>,
    method: &str,
    params: Value,
) -> RpcResult {
    match method {
        "ping" => Ok(json!({
            "engine": "Aetheris",
            "version": env!("CARGO_PKG_VERSION"),
            "gpu": state.gpu_name,
        })),

        "world.info" => {
            let m = state.world.manifest();
            Ok(json!({
                "name": m.name,
                "bounds_min": m.bounds_min,
                "bounds_max": m.bounds_max,
                "total_blocks": m.total_blocks,
                "spawn_pos": m.spawn_pos,
                "palette_size": state.world.registry().len(),
                "edited_bricks": state.world.edited_brick_count(),
            }))
        }

        "world.get_block" => {
            #[derive(Deserialize)]
            struct Params {
                x: i64,
                y: i64,
                z: i64,
            }
            let p: Params = parse_params(params)?;
            validate_block_pos([p.x, p.y, p.z])?;
            let id = state.world.get_block(p.x, p.y, p.z);
            let name = state.world.registry().get(id).name.clone();
            Ok(json!({
                "block_id": id.0,
                "name": name,
            }))
        }

        "world.set_block" => {
            #[derive(Deserialize)]
            struct Params {
                x: i64,
                y: i64,
                z: i64,
                block: Value,
            }
            let p: Params = parse_params(params)?;
            validate_block_pos([p.x, p.y, p.z])?;
            let new_id = resolve_block_value(&state.world, &p.block)?;
            let changes = state.world.apply_block_edits(&[([p.x, p.y, p.z], new_id)]);
            if let Some(&(_, old_id, applied_new)) = changes.first() {
                state.edit_history.push(EditAction { changes });
                Ok(json!({
                    "old_block_id": old_id.0,
                    "new_block_id": applied_new.0,
                    "changed": true,
                }))
            } else {
                let current = state.world.get_block(p.x, p.y, p.z);
                Ok(json!({
                    "old_block_id": current.0,
                    "new_block_id": current.0,
                    "changed": false,
                }))
            }
        }

        "world.fill_box" => {
            #[derive(Deserialize)]
            struct Params {
                min: [i64; 3],
                max: [i64; 3],
                block: Value,
            }
            let p: Params = parse_params(params)?;
            let lo = [
                p.min[0].min(p.max[0]),
                p.min[1].min(p.max[1]),
                p.min[2].min(p.max[2]),
            ];
            let hi = [
                p.min[0].max(p.max[0]),
                p.min[1].max(p.max[1]),
                p.min[2].max(p.max[2]),
            ];
            validate_block_pos(p.min)?;
            validate_block_pos(p.max)?;
            let vol = (hi[0] as i128 - lo[0] as i128 + 1)
                .saturating_mul(hi[1] as i128 - lo[1] as i128 + 1)
                .saturating_mul(hi[2] as i128 - lo[2] as i128 + 1);
            if vol <= 0 || vol > MAX_FILL_BOX_BLOCKS {
                return Err(invalid_params(format!(
                    "fill_box volume {vol} exceeds maximum {MAX_FILL_BOX_BLOCKS}"
                )));
            }
            let new_id = resolve_block_value(&state.world, &p.block)?;
            let changes = state.world.fill_box(lo, hi, new_id);
            let changed = changes.len();
            if changed > 0 {
                state.edit_history.push(EditAction { changes });
            }
            Ok(json!({ "changed": changed }))
        }

        "world.read_region" => {
            #[derive(Deserialize)]
            struct Params {
                min: [i64; 3],
                max: [i64; 3],
            }
            let p: Params = parse_params(params)?;
            let lo = [
                p.min[0].min(p.max[0]),
                p.min[1].min(p.max[1]),
                p.min[2].min(p.max[2]),
            ];
            let hi = [
                p.min[0].max(p.max[0]),
                p.min[1].max(p.max[1]),
                p.min[2].max(p.max[2]),
            ];
            validate_block_pos(p.min)?;
            validate_block_pos(p.max)?;
            let sx = hi[0] as i128 - lo[0] as i128 + 1;
            let sy = hi[1] as i128 - lo[1] as i128 + 1;
            let sz = hi[2] as i128 - lo[2] as i128 + 1;
            let vol = sx.saturating_mul(sy).saturating_mul(sz);
            if vol <= 0 || vol > MAX_READ_REGION_BLOCKS {
                return Err(invalid_params(format!(
                    "read_region volume {vol} exceeds maximum {MAX_READ_REGION_BLOCKS}"
                )));
            }
            let mut blocks = Vec::with_capacity(vol as usize);
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    for x in lo[0]..=hi[0] {
                        blocks.push(state.world.get_block(x, y, z).0);
                    }
                }
            }
            Ok(json!({
                "size": [sx as i64, sy as i64, sz as i64],
                "blocks": blocks,
            }))
        }

        "world.raycast" => {
            #[derive(Deserialize)]
            struct Params {
                origin: [f64; 3],
                dir: [f64; 3],
                max_dist: Option<f64>,
                hit_water: Option<bool>,
            }
            let p: Params = parse_params(params)?;
            validate_block_pos(p.origin.map(|v| v.floor() as i64))?;
            let max_dist = p.max_dist.unwrap_or(128.0);
            if !(0.0..=1_000_000.0).contains(&max_dist) {
                return Err(invalid_params("max_dist must be in 0..=1000000"));
            }
            let hit = raycast_voxel(
                &mut state.world,
                DVec3::from_array(p.origin),
                DVec3::from_array(p.dir),
                max_dist,
                p.hit_water.unwrap_or(false),
            );
            serde_json::to_value(hit).map_err(|e| (-32603, format!("serialize failed: {e}")))
        }

        "world.undo" => {
            let undone = state.edit_history.undo(&mut state.world).unwrap_or(0);
            Ok(json!({
                "undone_blocks": undone,
                "undo_remaining": state.edit_history.undo_len(),
            }))
        }

        "world.redo" => {
            let redone = state.edit_history.redo(&mut state.world).unwrap_or(0);
            Ok(json!({
                "redone_blocks": redone,
                "redo_remaining": state.edit_history.redo_len(),
            }))
        }

        "world.save_edits" => {
            #[derive(Deserialize)]
            struct Params {
                path: Option<String>,
            }
            let p: Params = parse_params(params)?;
            let target = match p.path {
                Some(s) if !s.trim().is_empty() => output_path(&s, "aethdelta")?.to_owned(),
                _ => state
                    .world
                    .edits_path()
                    .ok_or_else(|| invalid_params("no default save path"))?
                    .to_owned(),
            };
            let saved_bricks = state
                .world
                .save_edits_to(&target)
                .map_err(|e| (-32000, format!("save_edits failed: {e}")))?;
            Ok(json!({
                "saved_bricks": saved_bricks,
                "path": target.display().to_string(),
            }))
        }

        "camera.set" => {
            #[derive(Deserialize)]
            struct Params {
                pos: Option<[f64; 3]>,
                target: Option<[f64; 3]>,
                yaw_deg: Option<f32>,
                pitch_deg: Option<f32>,
                fov_deg: Option<f32>,
            }
            let p: Params = parse_params(params)?;
            if let Some(pos) = p.pos {
                validate_block_pos(pos.map(|v| v.floor() as i64))?;
                state.camera.pos = DVec3::from_array(pos);
            }
            if let Some(target) = p.target {
                state
                    .camera
                    .look_at(state.camera.pos, DVec3::from_array(target));
            }
            if let Some(yaw_deg) = p.yaw_deg {
                state.camera.yaw = yaw_deg.to_radians();
            }
            if let Some(pitch_deg) = p.pitch_deg {
                state.camera.pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
            }
            if let Some(fov_deg) = p.fov_deg {
                state.camera.fov_y_deg = fov_deg.clamp(20.0, 120.0);
            }
            Ok(json!({
                "pos": state.camera.pos.to_array(),
                "yaw_deg": state.camera.yaw.to_degrees(),
                "pitch_deg": state.camera.pitch.to_degrees(),
                "fov_deg": state.camera.fov_y_deg,
            }))
        }

        "environment.set" => {
            #[derive(Deserialize)]
            struct Params {
                sun_elevation: Option<f32>,
                sun_azimuth: Option<f32>,
                preset: Option<String>,
                exposure: Option<f32>,
            }
            let p: Params = parse_params(params)?;
            if let Some(el) = p.sun_elevation {
                state.sun_elev = el;
            }
            if let Some(az) = p.sun_azimuth {
                state.sun_azim = az;
            }
            let mut quality_dirty = false;
            if let Some(ref preset_str) = p.preset {
                let preset: QualityPreset = preset_str.parse().map_err(invalid_params)?;
                state.preset = preset;
                state.quality = preset.config();
                if state.manual_exposure.is_some() {
                    state.quality.enable_auto_exposure = false;
                }
                quality_dirty = true;
            }
            if let Some(exp) = p.exposure {
                state.manual_exposure = Some(exp);
                state.quality.enable_auto_exposure = false;
                quality_dirty = true;
            }
            if quality_dirty && let Some(ren) = backend {
                ren.apply_quality(state.quality, state.manual_exposure)
                    .map_err(|e| (-32000, e))?;
            }
            Ok(json!({
                "sun_elevation": state.sun_elev,
                "sun_azimuth": state.sun_azim,
                "preset": state.preset.label(),
                "exposure": state.manual_exposure,
                "auto_exposure": state.quality.enable_auto_exposure,
            }))
        }

        "render.screenshot" => {
            #[derive(Deserialize)]
            struct Params {
                path: String,
                frames: Option<u32>,
                sse: Option<f32>,
            }
            let p: Params = parse_params(params)?;
            let path = output_path(&p.path, "png")?;
            let frames = p.frames.unwrap_or(12).max(2);
            if frames > 4096 {
                return Err(invalid_params("frames exceeds 4096"));
            }
            let ren =
                backend.ok_or_else(|| (-32000, "GPU render backend unavailable".to_string()))?;
            let sse = p.sse.unwrap_or(state.sse);
            let telemetry = ren
                .render_screenshot(state, path, frames, sse)
                .map_err(|e| (-32000, e))?;
            Ok(json!({
                "path": p.path,
                "width": state.width,
                "height": state.height,
                "telemetry": telemetry,
            }))
        }

        "metrics.get" => {
            let nodes = backend.map(|b| b.resident_node_count());
            state.refresh_live_metrics(nodes);
            serde_json::to_value(&state.last_telemetry)
                .map_err(|e| (-32603, format!("serialize failed: {e}")))
        }

        "shutdown" => {
            state.shutdown_requested = true;
            Ok(json!({ "ok": true }))
        }

        other => Err((-32601, format!("Method not found: '{other}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aetheris_core::MaterialRegistry;
    use aetheris_world::VoxelWorld;

    fn make_test_state() -> RpcState {
        let mut vw = VoxelWorld::new();
        for x in -4..=4 {
            for z in -4..=4 {
                vw.set_block(x, 0, z, BlockId::STONE);
            }
        }
        vw.compact_all();
        let stream =
            AethStreamWorld::from_voxel_world(vw, MaterialRegistry::new(), "rpc_unit_test");
        let preset = QualityPreset::High;
        RpcState::new(
            stream,
            Camera::default(),
            1280,
            720,
            preset,
            preset.config(),
            None,
            24.0,
            135.0,
            2.0,
            true,
            "headless-test-gpu".to_string(),
        )
    }

    fn call(state: &mut RpcState, req: Value) -> Value {
        let line = req.to_string();
        let resp = handle_json_rpc_line(state, None, &line);
        serde_json::from_str(&resp).expect("valid JSON response")
    }

    #[test]
    fn rpc_rejects_nonlocal_addresses_and_wrong_output_types() {
        assert!(bind_loopback("0.0.0.0:0").is_err());
        assert!(bind_loopback("[::]:0").is_err());
        assert!(output_path("manifest.json", "aethdelta").is_err());
        assert!(output_path("shot.PNG", "png").is_ok());
    }

    #[test]
    fn bad_frames_do_not_desynchronize_rpc() {
        let mut input = vec![b' '; MAX_REQUEST_BYTES + 2];
        input.extend_from_slice(b"\n\xff\n{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}\n");
        let mut out = Vec::new();
        serve_line_stream(
            &mut input.as_slice(),
            &mut out,
            &mut make_test_state(),
            None,
        )
        .unwrap();
        let replies: Vec<Value> = serde_json::Deserializer::from_slice(&out)
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(replies.len(), 3);
        assert_eq!(replies[0]["error"]["code"], -32600);
        assert_eq!(replies[1]["error"]["code"], -32700);
        assert!(replies[2]["result"].is_object());
    }

    #[test]
    fn coordinates_cannot_alias_another_brick() {
        let mut state = make_test_state();
        for method in [
            "world.set_block",
            "world.get_block",
            "world.fill_box",
            "world.read_region",
        ] {
            let x = 1_i64 << 37;
            let response = call(
                &mut state,
                json!({
                    "jsonrpc":"2.0", "id":1, "method":method,
                    "params":{"x":x, "y":0, "z":0, "block":"gold", "min":[x,0,0], "max":[x,0,0]}
                }),
            );
            assert_eq!(response["error"]["code"], -32602);
        }
        assert_eq!(state.world.edit_epoch(), 0);
    }

    #[test]
    fn json_rpc_errors_and_ping_work() {
        let mut state = make_test_state();
        let bad_json: Value =
            serde_json::from_str(&handle_json_rpc_line(&mut state, None, "{not json")).unwrap();
        assert_eq!(bad_json["error"]["code"], -32700);

        let bad_ver = call(
            &mut state,
            json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
        );
        assert_eq!(bad_ver["error"]["code"], -32600);

        let missing = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 2, "method": "no.such.method"}),
        );
        assert_eq!(missing["error"]["code"], -32601);

        let ping = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": "p1", "method": "ping"}),
        );
        assert_eq!(ping["id"], "p1");
        assert_eq!(ping["result"]["engine"], "Aetheris");
        assert_eq!(ping["result"]["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(ping["result"]["gpu"], "headless-test-gpu");
    }

    #[test]
    fn world_editing_raycast_undo_redo_and_camera_work_without_vulkan() {
        let mut state = make_test_state();

        let info = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 1, "method": "world.info"}),
        );
        assert_eq!(info["result"]["name"], "rpc_unit_test");

        // world.set_block with string alias & numeric ID
        let set_gold = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 2, "method": "world.set_block", "params": {"x": 2, "y": 3, "z": 1, "block": "gold"}}),
        );
        assert_eq!(set_gold["result"]["changed"], true);
        assert_eq!(set_gold["result"]["new_block_id"], BlockId::GOLD_TRIM.0);

        let get_gold = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 3, "method": "world.get_block", "params": {"x": 2, "y": 3, "z": 1}}),
        );
        assert_eq!(get_gold["result"]["block_id"], BlockId::GOLD_TRIM.0);

        // world.fill_box + volume cap guard
        let too_big = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 4, "method": "world.fill_box", "params": {"min": [0,0,0], "max": [200,200,200], "block": "stone"}}),
        );
        assert_eq!(too_big["error"]["code"], -32602);

        let fill = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 5, "method": "world.fill_box", "params": {"min": [0, 1, 0], "max": [1, 2, 1], "block": 13}}),
        );
        assert_eq!(fill["result"]["changed"], 8);

        // world.read_region verifies x + sx * (z + sz * y) ordering and cap guard
        let read_too_big = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 6, "method": "world.read_region", "params": {"min": [0,0,0], "max": [63,63,63]}}),
        );
        assert_eq!(read_too_big["error"]["code"], -32602);

        let region = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 7, "method": "world.read_region", "params": {"min": [0, 1, 0], "max": [1, 2, 1]}}),
        );
        assert_eq!(region["result"]["size"], json!([2, 2, 2]));
        assert_eq!(
            region["result"]["blocks"],
            json!([13, 13, 13, 13, 13, 13, 13, 13])
        );

        // world.raycast hits the filled crystal pillar
        let ray = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 8, "method": "world.raycast", "params": {"origin": [-3.5, 1.5, 0.5], "dir": [1.0, 0.0, 0.0]}}),
        );
        assert_eq!(ray["result"]["block"], json!([0, 1, 0]));
        assert_eq!(ray["result"]["block_id"], 13);

        // Undo fill_box -> blocks return to air; Redo restores them
        let undo = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 9, "method": "world.undo"}),
        );
        assert_eq!(undo["result"]["undone_blocks"], 8);
        assert_eq!(undo["result"]["undo_remaining"], 1);
        assert_eq!(state.world.get_block(0, 1, 0), BlockId::AIR);

        let redo = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 10, "method": "world.redo"}),
        );
        assert_eq!(redo["result"]["redone_blocks"], 8);
        assert_eq!(redo["result"]["redo_remaining"], 0);
        assert_eq!(state.world.get_block(0, 1, 0), BlockId(13));

        // camera.set + environment.set + shutdown
        let cam = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 11, "method": "camera.set", "params": {"pos": [10.0, 20.0, 30.0], "target": [0.0, 20.0, 30.0], "fov_deg": 75.0}}),
        );
        assert_eq!(cam["result"]["pos"], json!([10.0, 20.0, 30.0]));
        assert_eq!(cam["result"]["fov_deg"], 75.0);
        assert!((cam["result"]["yaw_deg"].as_f64().unwrap() + 90.0).abs() < 1e-3);

        let env = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 12, "method": "environment.set", "params": {"sun_elevation": 42.0, "preset": "ultra", "exposure": 1.4}}),
        );
        assert_eq!(env["result"]["preset"], "Ultra");
        assert!((env["result"]["exposure"].as_f64().unwrap() - 1.4).abs() < 1e-5);

        let metrics = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 13, "method": "metrics.get"}),
        );
        assert_eq!(metrics["result"]["gpu_name"], "headless-test-gpu");

        let delta_path = std::env::temp_dir().join("aetheris_rpc_test_edits.aethdelta");
        let _ = std::fs::remove_file(&delta_path);
        let save = call(
            &mut state,
            json!({"jsonrpc": "2.0", "id": 14, "method": "world.save_edits", "params": {"path": delta_path.display().to_string()}}),
        );
        assert!(save["result"]["saved_bricks"].as_u64().unwrap() >= 1);
        assert!(delta_path.exists());
        let _ = std::fs::remove_file(&delta_path);

        // Stream framing roundtrip stops cleanly on shutdown even with trailing requests.
        let mut input = std::io::Cursor::new(
            concat!(
                "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"ping\"}\n",
                "{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"shutdown\"}\n",
                "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"ping\"}\n",
            )
            .as_bytes(),
        );
        let mut output = Vec::new();
        serve_line_stream(&mut input, &mut output, &mut state, None).unwrap();
        let out_str = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(state.shutdown_requested);
    }
}
