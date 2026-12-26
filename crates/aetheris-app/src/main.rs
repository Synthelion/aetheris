//! Aetheris Voxel Engine entry point:
//! - Streaming `.mca` -> `.aeth` megastructure converter
//! - `.aeth` / `.litematic` / `.schem` / `showcase` streaming loader
//! - Headless benchmark + PNG/JSON capture, Headless JSON-RPC 2.0 Agent API,
//!   and Interactive Freecam / Explorer / Builder viewport.

mod interactive;
mod menu;
mod player;
mod rpc;

use aetheris_core::{
    BlockId, Camera, MaterialRegistry, QualityPreset, TelemetrySnapshot, bytes_to_mib,
    read_process_rss_bytes,
};
use aetheris_vk::{AetherisRenderer, VkContext, vk};
use aetheris_world::{
    AethStreamWorld, VoxelWorld, convert_mca_dir_to_aeth, generate_showcase_world,
    load_litematic_file, load_schem_file,
};
use clap::Parser;
use glam::DVec3;
use interactive::{run_interactive, sun_dir_from_angles};
use std::fs;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct FrameTimingStats {
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

pub(crate) fn compute_frame_timing_stats(samples: &[f64]) -> FrameTimingStats {
    if samples.is_empty() {
        return FrameTimingStats::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let sum: f64 = sorted.iter().sum();
    let percentile = |q: f64| -> f64 {
        let idx = (((n - 1) as f64) * q).ceil() as usize;
        sorted[idx.min(n - 1)]
    };
    FrameTimingStats {
        avg_ms: sum / n as f64,
        p95_ms: percentile(0.95),
        p99_ms: percentile(0.99),
        max_ms: sorted[n - 1],
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "aetheris",
    version,
    about = "64-bit Rust + Vulkan 1.3 voxel engine"
)]
struct Cli {
    /// Convert a Minecraft Anvil save directory (containing region/*.mca) into a streaming .aeth archive
    #[arg(long)]
    import_mca: Option<PathBuf>,

    /// Output directory for --import-mca (default: worlds/world.aeth)
    #[arg(long)]
    aeth_out: Option<PathBuf>,

    /// World to load: .aeth directory, .litematic file, .schem file, "showcase", or "flat"
    #[arg(long)]
    world: Option<String>,

    /// Screen-Space Error threshold in pixels for octree LOD selection
    #[arg(long, default_value_t = 2.0)]
    sse: f32,

    /// Disable previous-frame Reverse-Z Hi-Z occlusion culling (frustum culling remains active)
    #[arg(long)]
    disable_hiz: bool,

    /// Run without opening a window, render frames, and optionally save PNG & telemetry JSON
    #[arg(long)]
    headless: bool,

    /// Start interactive mode on the Main Menu / World Switcher screen
    #[arg(long)]
    menu: bool,

    /// Run headless JSON-RPC 2.0 Agent API over stdin/stdout (newline-delimited)
    #[arg(long)]
    rpc_stdio: bool,

    /// Run unauthenticated JSON-RPC on loopback only (e.g. 127.0.0.1:7878)
    #[arg(long)]
    rpc_tcp: Option<String>,

    #[arg(long, default_value_t = 1280)]
    width: u32,

    #[arg(long, default_value_t = 720)]
    height: u32,

    /// Number of frames to render in headless mode before capturing final output
    #[arg(long, default_value_t = 30)]
    frames: u32,

    /// Camera world position as x,y,z (if omitted, uses world spawn/default)
    #[arg(long, allow_hyphen_values = true)]
    camera: Option<String>,

    /// Optional camera look-at target as x,y,z (overrides yaw/pitch)
    #[arg(long, allow_hyphen_values = true)]
    target: Option<String>,

    #[arg(long, default_value_t = -42.0, allow_hyphen_values = true)]
    yaw: f32,

    #[arg(long, default_value_t = -14.0, allow_hyphen_values = true)]
    pitch: f32,

    #[arg(long, default_value_t = 24.0, allow_hyphen_values = true)]
    sun_elevation: f32,

    #[arg(long, default_value_t = 135.0, allow_hyphen_values = true)]
    sun_azimuth: f32,

    /// Output PNG path in headless mode
    #[arg(long)]
    screenshot: Option<PathBuf>,

    /// Output telemetry JSON path in headless mode
    #[arg(long)]
    metrics_json: Option<PathBuf>,

    /// Graphics quality preset: low, medium, high, ultra
    #[arg(long, default_value = "high")]
    preset: String,

    /// Optional Minecraft LabPBR resource pack directory override
    #[arg(long)]
    resource_pack: Option<PathBuf>,

    /// Select Vulkan physical device by case-insensitive name substring (or set AETHERIS_GPU)
    #[arg(long)]
    gpu: Option<String>,

    /// Disable volumetric clouds
    #[arg(long)]
    disable_clouds: bool,

    /// Disable Temporal Anti-Aliasing
    #[arg(long)]
    disable_taa: bool,

    /// Disable auto-exposure and force a fixed manual exposure multiplier
    #[arg(long, allow_hyphen_values = true)]
    exposure: Option<f32>,
}

fn parse_vec3(s: &str) -> Result<DVec3, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("Expected x,y,z coordinate, got '{s}'"));
    }
    let x: f64 = parts[0].trim().parse().map_err(|e| format!("bad x: {e}"))?;
    let y: f64 = parts[1].trim().parse().map_err(|e| format!("bad y: {e}"))?;
    let z: f64 = parts[2].trim().parse().map_err(|e| format!("bad z: {e}"))?;
    let pos = DVec3::new(x, y, z);
    if !pos.is_finite()
        || aetheris_core::split_block_coord(x.floor() as i64, y.floor() as i64, z.floor() as i64)
            .is_none()
    {
        return Err(format!("coordinate outside world bounds: {s}"));
    }
    Ok(pos)
}

pub(crate) fn save_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let file =
        tempfile::NamedTempFile::new_in(parent).map_err(|e| format!("create png failed: {e}"))?;
    let writer = BufWriter::new(&file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("png write_header failed: {e}"))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|e| format!("png write_image_data failed: {e}"))?;
    png_writer
        .finish()
        .map_err(|e| format!("finish png failed: {e}"))?;
    file.persist(path)
        .map_err(|e| format!("publish png failed: {e}"))?;
    Ok(())
}

pub(crate) fn generate_flat_sandbox_world() -> AethStreamWorld {
    let reg = MaterialRegistry::new();
    let mut w = VoxelWorld::new();
    w.fill_box([-128, -4, -128], [127, -2, 127], BlockId::STONE);
    w.fill_box([-128, -1, -128], [127, -1, 127], BlockId::DIRT);
    w.fill_box([-128, 0, -128], [127, 0, 127], BlockId::GRASS);
    AethStreamWorld::from_voxel_world(w, reg, "Flat_Sandbox_256x256")
}

pub(crate) fn default_spawn_pos_for_world(spec: &str, world: &AethStreamWorld) -> DVec3 {
    if spec == "showcase" {
        DVec3::new(110.0, 77.0, 122.0)
    } else if spec == "flat" || spec == "flat_sandbox" {
        DVec3::new(0.0, 12.0, 36.0)
    } else {
        DVec3::from_array(world.manifest().spawn_pos)
    }
}

fn builtin_edits_path(name: &str) -> PathBuf {
    let data = std::env::var_os("XDG_DATA_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("output"));
    data.join("aetheris/edits")
        .join(format!("{name}.aethdelta"))
}

fn showcase_world() -> AethStreamWorld {
    AethStreamWorld::from_voxel_world(
        generate_showcase_world(),
        MaterialRegistry::new(),
        "Floating_Citadel_Showcase",
    )
}

pub(crate) fn load_stream_world(spec: &str) -> Result<AethStreamWorld, String> {
    if spec == "showcase" {
        return showcase_world().with_edits(builtin_edits_path("showcase"));
    }
    if spec == "flat" || spec == "flat_sandbox" {
        return generate_flat_sandbox_world().with_edits(builtin_edits_path("flat"));
    }

    let path = Path::new(spec);
    if path.is_dir() && path.join("manifest.json").exists() {
        return AethStreamWorld::open(path);
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut reg = MaterialRegistry::new();
    let (w, _, _) = match ext.as_str() {
        "litematic" => load_litematic_file(path, &mut reg)?,
        "schem" => load_schem_file(path, &mut reg)?,
        _ => {
            return Err(format!(
                "Unsupported world path '{spec}'. Expected 'showcase', 'flat', a .aeth directory, .litematic, or .schem"
            ));
        }
    };
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or(&ext);
    AethStreamWorld::from_voxel_world(w, reg, name)
        .with_edits(path.with_added_extension("aethdelta"))
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();

    if let Some(ref save_dir) = cli.import_mca {
        let out_dir = cli
            .aeth_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("worlds/world.aeth"));
        let t0 = Instant::now();
        println!(
            "Importing Minecraft Anvil save '{}' -> '{}'...",
            save_dir.display(),
            out_dir.display()
        );
        let manifest = convert_mca_dir_to_aeth(save_dir, &out_dir)?;
        let elapsed = t0.elapsed().as_secs_f64();
        let rss_mib = bytes_to_mib(read_process_rss_bytes());
        println!(
            "Import complete in {:.2}s | Blocks: {} | Bounds: {:?}..{:?} | LOD counts: {:?} | RSS: {:.1} MiB",
            elapsed,
            manifest.total_blocks,
            manifest.bounds_min,
            manifest.bounds_max,
            manifest.lod_counts,
            rss_mib
        );
        if cli.screenshot.is_none()
            && cli.metrics_json.is_none()
            && !cli.headless
            && !cli.rpc_stdio
            && cli.rpc_tcp.is_none()
        {
            return Ok(());
        }
    }

    let (mut world_spec, start_in_menu) = match cli.world.clone() {
        Some(w) => (w, cli.menu),
        None => {
            if !cli.headless && !cli.rpc_stdio && cli.rpc_tcp.is_none() && cli.import_mca.is_none()
            {
                (interactive::find_default_world(), true)
            } else {
                ("showcase".to_string(), cli.menu)
            }
        }
    };

    let mut startup_error = None;
    let mut stream_world = match load_stream_world(&world_spec) {
        Ok(world) => world,
        Err(e) if start_in_menu && !cli.headless && !cli.rpc_stdio && cli.rpc_tcp.is_none() => {
            let msg = format!("Could not open '{world_spec}': {e}");
            eprintln!("{msg}");
            startup_error = Some(msg);
            let failed_showcase = world_spec == "showcase";
            world_spec = "showcase".into();
            // Never overwrite a damaged showcase overlay with a fresh world.
            if failed_showcase {
                showcase_world()
            } else {
                load_stream_world("showcase").unwrap_or_else(|_| showcase_world())
            }
        }
        Err(e) => return Err(e),
    };
    let default_cam = default_spawn_pos_for_world(&world_spec, &stream_world);
    let cam_pos = match &cli.camera {
        Some(s) => parse_vec3(s)?,
        None => default_cam,
    };

    let mut camera = Camera {
        pos: cam_pos,
        yaw: cli.yaw.to_radians(),
        pitch: cli.pitch.to_radians(),
        ..Default::default()
    };
    if let Some(ref tgt_str) = cli.target {
        let tgt = parse_vec3(tgt_str)?;
        camera.look_at(cam_pos, tgt);
    }

    let preset: QualityPreset = cli.preset.parse()?;
    let mut initial_quality = preset.config();
    if cli.disable_clouds {
        initial_quality.cloud_steps = 0;
    }
    if cli.disable_taa {
        initial_quality.enable_taa = false;
    }
    if cli.exposure.is_some() {
        initial_quality.enable_auto_exposure = false;
    }

    if cli.rpc_stdio {
        return rpc::run_rpc_stdio(
            stream_world,
            camera,
            cli.width,
            cli.height,
            preset,
            initial_quality,
            cli.exposure,
            cli.resource_pack.as_deref(),
            cli.gpu.as_deref(),
            cli.sun_elevation,
            cli.sun_azimuth,
            cli.sse,
            !cli.disable_hiz,
        );
    }

    if let Some(ref addr) = cli.rpc_tcp {
        return rpc::run_rpc_tcp(
            addr,
            stream_world,
            camera,
            cli.width,
            cli.height,
            preset,
            initial_quality,
            cli.exposure,
            cli.resource_pack.as_deref(),
            cli.gpu.as_deref(),
            cli.sun_elevation,
            cli.sun_azimuth,
            cli.sse,
            !cli.disable_hiz,
        );
    }

    if !cli.headless {
        return run_interactive(
            stream_world,
            world_spec,
            camera,
            cli.sun_elevation,
            cli.sun_azimuth,
            cli.sse,
            !cli.disable_hiz,
            cli.width,
            cli.height,
            preset,
            initial_quality,
            cli.exposure,
            cli.resource_pack,
            cli.gpu,
            start_in_menu,
            startup_error,
        );
    }

    let ctx = VkContext::new_headless_with_gpu(cli.gpu.as_deref())?;
    let mut renderer = AetherisRenderer::new(
        &ctx,
        cli.width,
        cli.height,
        true,
        vk::Format::R8G8B8A8_SRGB,
        stream_world.registry(),
        preset,
        cli.resource_pack.as_deref(),
    )?;
    renderer.enable_hiz = !cli.disable_hiz;
    renderer.set_quality(&ctx, initial_quality)?;
    if let Some(exp) = cli.exposure {
        renderer.manual_exposure = exp;
    }
    let uploaded =
        renderer.sync_lod_world(&ctx, &mut stream_world, &camera, cli.sse, usize::MAX)?;
    println!(
        "Loaded world '{}' | Resident LOD nodes: {} (uploaded {}) | Cache RAM: {:.1} MiB",
        stream_world.manifest().name,
        renderer.resident_node_count(),
        uploaded,
        bytes_to_mib(stream_world.brick_cache_ram_bytes() as u64)
    );

    let sun_dir = sun_dir_from_angles(cli.sun_elevation, cli.sun_azimuth);
    let total_frames = cli.frames.max(2);

    let mut steady_start = Instant::now();
    let mut frame_times_ms = Vec::with_capacity((total_frames - 1) as usize);
    let mut gpu_ms_acc = 0.0_f64;
    let mut gpu_ms_samples = 0_u64;
    let mut final_pixels = None;
    let mut final_stats = Default::default();

    for i in 0..total_frames {
        let frame_t0 = Instant::now();
        if i == 1 {
            steady_start = frame_t0;
        }
        let is_last = i + 1 == total_frames;
        let (pixels, stats) =
            renderer.render_frame_headless(&ctx, &camera, sun_dir, 1.0 / 60.0, is_last)?;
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

    let steady_elapsed = steady_start.elapsed().as_secs_f64().max(1e-6);
    let measured_frames = (total_frames - 1) as f64;
    let timing = compute_frame_timing_stats(&frame_times_ms);
    let fps = measured_frames / steady_elapsed;
    let avg_gpu_ms = if gpu_ms_samples > 0 {
        gpu_ms_acc / gpu_ms_samples as f64
    } else {
        final_stats.gpu_frame_ms
    };

    let brick_cache_ram_mib = bytes_to_mib(stream_world.brick_cache_ram_bytes() as u64);
    let snapshot = TelemetrySnapshot {
        gpu_name: ctx.gpu_name.clone(),
        resolution: [cli.width, cli.height],
        frames_rendered: total_frames as u64,
        fps,
        frame_time_ms: timing.avg_ms,
        gpu_frame_ms: avg_gpu_ms,
        rss_mib: bytes_to_mib(read_process_rss_bytes()),
        world_ram_mib: brick_cache_ram_mib,
        brick_cache_ram_mib,
        vram_allocated_mib: bytes_to_mib(final_stats.vram.allocator_used_bytes),
        vram_mega_buffer_mib: final_stats.vram_mega_buffer_mib,
        vram_driver_usage_mib: bytes_to_mib(final_stats.vram.driver_usage_bytes),
        vram_driver_budget_mib: bytes_to_mib(final_stats.vram.driver_budget_bytes),
        bricks_loaded: stream_world.manifest().lod_counts[0],
        bricks_uniform: 0,
        bricks_paletted: 0,
        lod_nodes_resident: renderer.resident_node_count(),
        gpu_meshes_total: final_stats.gpu_meshes_total,
        gpu_meshes_visible: final_stats.gpu_meshes_visible,
        gpu_meshes_culled: final_stats.gpu_meshes_culled,
        triangles: final_stats.triangles,
        draw_calls: final_stats.draw_calls,
        camera_pos: camera.pos.to_array(),
        sun_elevation_deg: cli.sun_elevation,
        sun_azimuth_deg: cli.sun_azimuth,
    };

    if let Some(ref png_path) = cli.screenshot {
        let rgba = final_pixels.ok_or_else(|| "missing readback pixels".to_string())?;
        save_png(png_path, cli.width, cli.height, &rgba)?;
        println!("Saved screenshot: {}", png_path.display());
    }
    if let Some(ref json_path) = cli.metrics_json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        let json = serde_json::to_string_pretty(&snapshot)
            .map_err(|e| format!("json serialize failed: {e}"))?;
        fs::write(json_path, json).map_err(|e| format!("write metrics json failed: {e}"))?;
        println!("Saved metrics: {}", json_path.display());
    }

    println!(
        "Aetheris Headless | GPU: {} | {}x{} | FPS: {:.1} (CPU avg {:.2} ms | p95 {:.2} | p99 {:.2} | max {:.2} ms, GPU {:.2} ms) | RSS: {:.1} MiB (Cache {:.1} MiB) | VRAM: {:.1} MiB (Arena {:.1} MiB) | Culled: {}/{} | Tris: {}",
        snapshot.gpu_name,
        cli.width,
        cli.height,
        snapshot.fps,
        timing.avg_ms,
        timing.p95_ms,
        timing.p99_ms,
        timing.max_ms,
        snapshot.gpu_frame_ms,
        snapshot.rss_mib,
        snapshot.brick_cache_ram_mib,
        snapshot.vram_allocated_mib,
        snapshot.vram_mega_buffer_mib,
        snapshot.gpu_meshes_culled,
        snapshot.gpu_meshes_total,
        snapshot.triangles
    );

    renderer.destroy(&ctx);
    drop(ctx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_timing_stats_computes_avg_p95_p99_max() {
        let samples: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let stats = compute_frame_timing_stats(&samples);
        assert!((stats.avg_ms - 50.5).abs() < 1e-9);
        assert!((stats.p95_ms - 96.0).abs() < 1e-9);
        assert!((stats.p99_ms - 100.0).abs() < 1e-9);
        assert!((stats.max_ms - 100.0).abs() < 1e-9);
    }
}
