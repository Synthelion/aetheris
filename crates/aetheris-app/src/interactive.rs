//! Interactive `winit` + `egui` viewport with Freecam/Explorer/Builder modes,
//! Engine Main Menu & Pause Overlay, World Switcher + `.mca` Importer,
//! Waypoints & Coordinate Teleport, Photo Mode, and F3 Telemetry HUD.

use crate::menu::{
    MenuAction, MenuContext, MenuPage, MenuState, WorldBookmark, draw_menu, draw_quality_controls,
    load_world_bookmarks, save_world_bookmarks,
};
use crate::player::{ControlMode, PlayerPhysics};
use crate::{compute_frame_timing_stats, default_spawn_pos_for_world, load_stream_world};
use aetheris_core::{
    BlockId, Camera, MemoryBudgets, QualityConfig, QualityPreset, TelemetrySnapshot, bytes_to_mib,
    read_process_rss_bytes, split_block_coord,
};
use aetheris_vk::{AetherisRenderer, FrameGpuStats, VkContext, VkSwapchain};
use aetheris_world::{
    AethManifest, AethStreamWorld, BrushShape, EditAction, EditHistory, RaycastHit, VoxelClipboard,
    collect_brush_coords, convert_mca_dir_to_aeth, raycast_voxel,
};
use glam::{DVec2, DVec3, Vec2, Vec3};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{CursorGrabMode, Window, WindowId};

const MAX_FILL_CLIPBOARD_BLOCKS: i128 = 250_000;
const FRAME_RING_CAPACITY: usize = 120;
const TITLE_ORBIT_ANGULAR_SPEED: f64 = 0.045;
const DT_MIN_SEC: f32 = 0.0005;
const DT_MAX_SEC: f32 = 0.05;
const FREECAM_VEL_RESPONSE_HZ: f64 = 14.0;
const LOOK_SMOOTH_RESPONSE_HZ: f32 = 55.0;
const MOUSE_DELTA_SPIKE_CLAMP: f64 = 500.0;

fn load_window_icon() -> Option<winit::window::Icon> {
    const ICON_PNG: &[u8] = include_bytes!("../../../packaging/aetheris.png");
    let mut decoder = png::Decoder::new(ICON_PNG);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    winit::window::Icon::from_rgba(buf, info.width, info.height).ok()
}

fn default_screenshot_path() -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dir = if let Ok(pics) = std::env::var("XDG_PICTURES_DIR")
        && !pics.trim().is_empty()
    {
        PathBuf::from(pics.trim()).join("Aetheris")
    } else if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        PathBuf::from(home).join("Pictures").join("Aetheris")
    } else {
        PathBuf::from("screenshots")
    };
    dir.join(format!("aetheris_{ts}.png"))
}

#[inline]
fn clamp_frame_dt(raw_dt: f32) -> f32 {
    if !raw_dt.is_finite() {
        return DT_MIN_SEC;
    }
    raw_dt.clamp(DT_MIN_SEC, DT_MAX_SEC)
}

#[inline]
fn step_freecam_velocity(current_vel: DVec3, target_vel: DVec3, dt: f32) -> DVec3 {
    let dt_clamped = clamp_frame_dt(dt) as f64;
    let alpha = 1.0 - (-FREECAM_VEL_RESPONSE_HZ * dt_clamped).exp();
    let mut next = current_vel.lerp(target_vel, alpha);
    if target_vel == DVec3::ZERO && next.length_squared() < 1e-8 {
        next = DVec3::ZERO;
    }
    next
}

#[inline]
fn filter_mouse_delta(dx: f64, dy: f64, ignore_next: &mut bool) -> Option<DVec2> {
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    if *ignore_next {
        *ignore_next = false;
        return None;
    }
    Some(DVec2::new(
        dx.clamp(-MOUSE_DELTA_SPIKE_CLAMP, MOUSE_DELTA_SPIKE_CLAMP),
        dy.clamp(-MOUSE_DELTA_SPIKE_CLAMP, MOUSE_DELTA_SPIKE_CLAMP),
    ))
}

#[inline]
fn apply_camera_look_delta(camera: &mut Camera, delta_yaw: f32, delta_pitch: f32) {
    if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
        return;
    }
    camera.add_look_delta(delta_yaw, delta_pitch);
    let two_pi = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    camera.yaw = (camera.yaw + pi).rem_euclid(two_pi) - pi;
}

pub fn sun_dir_from_angles(elev_deg: f32, azim_deg: f32) -> Vec3 {
    let e = elev_deg.to_radians();
    let a = azim_deg.to_radians();
    Vec3::new(a.cos() * e.cos(), e.sin(), a.sin() * e.cos()).normalize()
}

/// Compute generic orbiting panorama eye & look target strictly from `manifest.bounds_min/max`.
pub(crate) fn compute_world_orbit_pose(manifest: &AethManifest, angle_rad: f64) -> (DVec3, DVec3) {
    let bmin = DVec3::new(
        manifest.bounds_min[0] as f64,
        manifest.bounds_min[1] as f64,
        manifest.bounds_min[2] as f64,
    );
    let bmax = DVec3::new(
        manifest.bounds_max[0] as f64,
        manifest.bounds_max[1] as f64,
        manifest.bounds_max[2] as f64,
    );
    let center = 0.5 * (bmin + bmax);
    let span = (bmax - bmin).abs();
    let max_horiz_span = span.x.max(span.z);
    let radius = (max_horiz_span * 1.45).clamp(65.0, 4200.0);
    let height = center.y + span.y * 0.12;
    let eye = DVec3::new(
        center.x + radius * angle_rad.cos(),
        height,
        center.z + radius * angle_rad.sin(),
    );
    (eye, center)
}

fn builtin_bookmarks(spec: &str) -> Vec<WorldBookmark> {
    if spec != "showcase" {
        return Vec::new();
    }
    [
        (
            "Reflecting Court",
            "Pool and south entrance",
            [17., 11., 45.],
            [-9., 9., 17.],
        ),
        (
            "West Gallery",
            "Marble arcade and lanterns",
            [-28., 5., 26.],
            [-26., 6., -16.],
        ),
        (
            "Crystal Hall",
            "Inside the central spire",
            [7., 5., 10.],
            [0., 9., 0.],
        ),
        (
            "Eastern Falls",
            "Aqueduct and suspended crystal",
            [96., 16., 54.],
            [126., 4., 0.],
        ),
        (
            "High Gardens",
            "Both islands from the south",
            [0., 78., 209.],
            [0., 22., 0.],
        ),
    ]
    .into_iter()
    .map(|(name, subtitle, pos, target)| WorldBookmark {
        name: name.into(),
        subtitle: subtitle.into(),
        tag: "Showcase".into(),
        pos,
        target,
        default_mode: "Freecam".into(),
    })
    .collect()
}

fn build_world_spawn_bookmark(world_spec: &str, world: &AethStreamWorld) -> WorldBookmark {
    let manifest = world.manifest();
    let pos = default_spawn_pos_for_world(world_spec, world);
    let bmin = DVec3::new(
        manifest.bounds_min[0] as f64,
        manifest.bounds_min[1] as f64,
        manifest.bounds_min[2] as f64,
    );
    let bmax = DVec3::new(
        manifest.bounds_max[0] as f64,
        manifest.bounds_max[1] as f64,
        manifest.bounds_max[2] as f64,
    );
    let center = 0.5 * (bmin + bmax);
    let horiz_dist = ((pos.x - center.x).powi(2) + (pos.z - center.z).powi(2)).sqrt();
    let target = if world_spec == "showcase" {
        [0.0, 36.0, 0.0]
    } else if horiz_dist > 8.0 {
        [center.x, pos.y - 3.0, center.z]
    } else {
        [pos.x, pos.y - 2.0, pos.z - 40.0]
    };
    let default_mode = if world_spec == "flat" || world_spec == "flat_sandbox" {
        "Builder"
    } else {
        "Freecam"
    };
    WorldBookmark {
        name: format!("World Spawn ({})", manifest.name),
        subtitle: "Default world entry viewpoint".to_string(),
        tag: "Spawn".to_string(),
        pos: pos.to_array(),
        target,
        default_mode: default_mode.to_string(),
    }
}

/// Candidate world directories searched globally and locally in priority order:
/// `$AETHERIS_WORLDS_DIR`, `$XDG_DATA_HOME/aetheris/worlds` (`~/.local/share/aetheris/worlds`),
/// `/usr/share/aetheris/worlds`, and relative `./output` & `./worlds`.
pub fn discover_world_dirs() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(custom) = std::env::var("AETHERIS_WORLDS_DIR")
        && !custom.trim().is_empty()
    {
        candidates.push(PathBuf::from(custom.trim()));
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        candidates.push(PathBuf::from(xdg).join("aetheris").join("worlds"));
    } else if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        candidates.push(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("aetheris")
                .join("worlds"),
        );
    }
    candidates.push(PathBuf::from("/usr/share/aetheris/worlds"));
    candidates.push(PathBuf::from("output"));
    candidates.push(PathBuf::from("worlds"));

    let mut out = Vec::new();
    let mut seen_canon = HashSet::new();
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen_canon.insert(key) {
            out.push(dir);
        }
    }
    out
}

fn scan_available_worlds() -> Vec<String> {
    let mut aeth_dirs = Vec::new();
    let mut schem_files = Vec::new();
    let mut seen_canon: HashSet<PathBuf> = HashSet::new();

    for dir in discover_world_dirs() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut dir_aeth = Vec::new();
        let mut dir_schems = Vec::new();
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if path.is_dir() && path.join("manifest.json").exists() {
                if seen_canon.insert(canon) {
                    dir_aeth.push(path.to_string_lossy().into_owned());
                }
            } else if path.is_file() {
                let is_schem = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("litematic") || ext.eq_ignore_ascii_case("schem")
                    });
                if is_schem && seen_canon.insert(canon) {
                    dir_schems.push(path.to_string_lossy().into_owned());
                }
            }
        }
        dir_aeth.sort();
        dir_schems.sort();
        aeth_dirs.extend(dir_aeth);
        schem_files.extend(dir_schems);
    }

    let mut worlds = Vec::new();
    let mut seen_strings: HashSet<String> = HashSet::new();
    for p in aeth_dirs {
        if seen_strings.insert(p.clone()) {
            worlds.push(p);
        }
    }
    for builtin in ["showcase", "flat"] {
        let s = builtin.to_string();
        if seen_strings.insert(s.clone()) {
            worlds.push(s);
        }
    }
    for p in schem_files {
        if seen_strings.insert(p.clone()) {
            worlds.push(p);
        }
    }

    worlds
}

/// Return the default world for interactive launch (first discovered `.aeth` archive, or `"showcase"`).
pub fn find_default_world() -> String {
    let available = scan_available_worlds();
    let aeths: Vec<&String> = available
        .iter()
        .filter(|w| {
            let p = Path::new(w.as_str());
            p.is_dir() && p.join("manifest.json").exists()
        })
        .collect();
    if let Some(first) = aeths.first() {
        return (*first).clone();
    }
    "showcase".to_string()
}

fn build_default_hotbar(world: &AethStreamWorld) -> [BlockId; 9] {
    let specs: [(&[&str], BlockId); 9] = [
        (&["stone", "smooth_stone"], BlockId::STONE),
        (
            &["cobblestone", "mossy_stone", "stone"],
            BlockId::MOSSY_STONE,
        ),
        (
            &["stone_bricks", "stone_brick", "castle_brick"],
            BlockId::CASTLE_BRICK,
        ),
        (
            &["quartz", "marble", "carved_marble"],
            BlockId::CARVED_MARBLE,
        ),
        (
            &["oak_planks", "wood_planks", "timber_plank"],
            BlockId::TIMBER_PLANK,
        ),
        (
            &["bricks", "brick", "dark_slate_roof"],
            BlockId::CASTLE_BRICK,
        ),
        (&["gold_block", "gold", "gold_trim"], BlockId::GOLD_TRIM),
        (
            &[
                "sea_lantern",
                "crystal_cyan_emissive",
                "lantern_warm_emissive",
            ],
            BlockId::CRYSTAL_CYAN,
        ),
        (&["water"], BlockId::WATER),
    ];

    std::array::from_fn(|i| {
        let (candidates, fallback) = specs[i];
        for name in candidates {
            if let Some(id) = world.resolve_block_id(name) {
                return id;
            }
        }
        fallback
    })
}

fn facing_cardinal(fwd: Vec3) -> &'static str {
    if fwd.z.abs() >= fwd.x.abs() {
        if fwd.z <= 0.0 {
            "North (-Z)"
        } else {
            "South (+Z)"
        }
    } else if fwd.x >= 0.0 {
        "East (+X)"
    } else {
        "West (-X)"
    }
}

fn wrap_degrees_180(deg: f32) -> f32 {
    let d = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 { 180.0 } else { d }
}

fn on_off(b: bool) -> &'static str {
    if b { "ON" } else { "OFF" }
}

#[allow(clippy::too_many_arguments)]
pub fn run_interactive(
    stream_world: AethStreamWorld,
    world_spec: String,
    camera: Camera,
    sun_elev_deg: f32,
    sun_azim_deg: f32,
    sse_threshold: f32,
    enable_hiz: bool,
    width: u32,
    height: u32,
    preset: QualityPreset,
    quality: QualityConfig,
    manual_exposure: Option<f32>,
    resource_pack: Option<PathBuf>,
    gpu_filter: Option<String>,
    start_in_menu: bool,
    startup_error: Option<String>,
) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop::new failed: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let hotbar = build_default_hotbar(&stream_world);
    let mut available_worlds = scan_available_worlds();
    if !available_worlds.contains(&world_spec) {
        available_worlds.push(world_spec.clone());
    }
    let rpack_input = resource_pack
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();

    let (world_bookmarks, initial_menu_status) = match stream_world.source_dir() {
        Some(dir) => match load_world_bookmarks(dir) {
            Ok(bms) => (bms, None),
            Err(e) => (Vec::new(), Some(e)),
        },
        None => (builtin_bookmarks(&world_spec), None),
    };

    let menu_state = MenuState {
        page: MenuPage::Home,
        enable_sky_zones: true,
        custom_world_path: world_spec.clone(),
        resource_pack_input: rpack_input,
        ..Default::default()
    };

    let saved_play_camera = camera.clone();
    let initial_mode = if world_spec == "flat" || world_spec == "flat_sandbox" {
        ControlMode::Builder
    } else {
        ControlMode::Freecam
    };

    let mut app = InteractiveApp {
        saved_epoch: stream_world.edit_epoch(),
        confirm_leave: None,
        stream_world,
        world_spec,
        available_worlds,
        world_bookmarks,
        camera,
        saved_play_camera,
        sun_elev_deg,
        sun_azim_deg,
        cycle_sun: false,
        sun_cycle_phase: 0.5,
        sun_cycle_speed: 0.25_f32,
        sse_threshold,
        enable_hiz,
        enable_sky_zones: true,
        init_width: width,
        init_height: height,
        preset,
        quality,
        manual_exposure: manual_exposure.unwrap_or(1.15),
        resource_pack,
        gpu_filter,
        window: None,
        ctx: None,
        swapchain: None,
        renderer: None,
        egui_ctx: egui::Context::default(),
        egui_state: None,
        is_title_screen: start_in_menu,
        is_pause: false,
        orbit_time: 0.0,
        menu_state,
        control_mode: initial_mode,
        player: PlayerPhysics::default(),
        keys: HashSet::new(),
        rmb_down: false,
        cursor_locked: false,
        window_focused: true,
        ignore_next_mouse_delta: false,
        saw_device_mouse_motion: false,
        last_cursor_pos: None,
        freecam_vel: DVec3::ZERO,
        look_delta_accum: DVec2::ZERO,
        look_pending: Vec2::ZERO,
        show_f3: true,
        show_quick_tweaks: false,
        hud_hidden: false,
        cloud_band_y: [160.0, 420.0, 950.0],
        bloom_strength: 0.055,
        last_frame: Instant::now(),
        fps_smooth: 60.0,
        frame_history: VecDeque::with_capacity(FRAME_RING_CAPACITY),
        last_stats: FrameGpuStats::default(),
        frames_rendered: 0,
        hotbar,
        active_slot: 0,
        brush_shape: BrushShape::Single,
        brush_radius: 1,
        edit_history: EditHistory::new(256),
        pos1: None,
        pos2: None,
        clipboard: None,
        last_target_hit: None,
        builder_status: None,
        menu_status: startup_error.or(initial_menu_status),
        show_palette: false,
        palette_filter: String::new(),
        pending_world_load: None,
        pending_enter_mode: None,
        pending_rpack_reload: false,
        pending_screenshot: false,
        toast_message: None,
        mca_import_rx: None,
        should_quit: false,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("EventLoop run failed: {e}"))?;
    Ok(())
}

type McaImportResult = (String, Result<AethManifest, String>);

enum LeaveWorld {
    Quit,
    Load(String, Option<ControlMode>),
}

struct InteractiveApp {
    saved_epoch: u64,
    confirm_leave: Option<LeaveWorld>,
    stream_world: AethStreamWorld,
    world_spec: String,
    available_worlds: Vec<String>,
    world_bookmarks: Vec<WorldBookmark>,
    camera: Camera,
    saved_play_camera: Camera,
    sun_elev_deg: f32,
    sun_azim_deg: f32,
    cycle_sun: bool,
    sun_cycle_phase: f32,
    sun_cycle_speed: f32,
    sse_threshold: f32,
    enable_hiz: bool,
    enable_sky_zones: bool,
    init_width: u32,
    init_height: u32,
    preset: QualityPreset,
    quality: QualityConfig,
    manual_exposure: f32,
    resource_pack: Option<PathBuf>,
    gpu_filter: Option<String>,

    window: Option<Arc<Window>>,
    ctx: Option<VkContext>,
    swapchain: Option<VkSwapchain>,
    renderer: Option<AetherisRenderer>,

    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    is_title_screen: bool,
    is_pause: bool,
    orbit_time: f64,
    menu_state: MenuState,
    control_mode: ControlMode,
    player: PlayerPhysics,

    keys: HashSet<KeyCode>,
    rmb_down: bool,
    cursor_locked: bool,
    window_focused: bool,
    ignore_next_mouse_delta: bool,
    saw_device_mouse_motion: bool,
    last_cursor_pos: Option<(f64, f64)>,
    freecam_vel: DVec3,
    look_delta_accum: DVec2,
    look_pending: Vec2,
    show_f3: bool,
    show_quick_tweaks: bool,
    hud_hidden: bool,
    cloud_band_y: [f32; 3],
    bloom_strength: f32,
    last_frame: Instant,
    fps_smooth: f64,
    frame_history: VecDeque<f64>,
    last_stats: FrameGpuStats,
    frames_rendered: u64,

    hotbar: [BlockId; 9],
    active_slot: usize,
    brush_shape: BrushShape,
    brush_radius: i64,
    edit_history: EditHistory,
    pos1: Option<[i64; 3]>,
    pos2: Option<[i64; 3]>,
    clipboard: Option<VoxelClipboard>,
    last_target_hit: Option<RaycastHit>,
    builder_status: Option<String>,
    menu_status: Option<String>,
    show_palette: bool,
    palette_filter: String,

    pending_world_load: Option<String>,
    pending_enter_mode: Option<ControlMode>,
    pending_rpack_reload: bool,
    pending_screenshot: bool,
    toast_message: Option<(String, Instant)>,
    mca_import_rx: Option<mpsc::Receiver<McaImportResult>>,
    should_quit: bool,
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("Aetheris")
            .with_inner_size(LogicalSize::new(self.init_width, self.init_height))
            .with_window_icon(load_window_icon());
        #[cfg(target_os = "linux")]
        {
            attrs = winit::platform::wayland::WindowAttributesExtWayland::with_name(
                attrs, "aetheris", "aetheris",
            );
            attrs = winit::platform::x11::WindowAttributesExtX11::with_name(
                attrs, "aetheris", "aetheris",
            );
        }
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create_window failed"),
        );
        let dh = window.display_handle().unwrap().as_raw();
        let wh = window.window_handle().unwrap().as_raw();

        let ctx = VkContext::new_windowed_with_gpu(dh, wh, self.gpu_filter.as_deref())
            .expect("VkContext::new_windowed_with_gpu failed");
        let size = window.inner_size();
        let swapchain = VkSwapchain::new(&ctx, size.width.max(1), size.height.max(1))
            .expect("swapchain failed");
        let mut renderer = AetherisRenderer::new(
            &ctx,
            swapchain.extent.width,
            swapchain.extent.height,
            false,
            swapchain.format,
            self.stream_world.registry(),
            self.preset,
            self.resource_pack.as_deref(),
        )
        .expect("AetherisRenderer::new failed");
        renderer.enable_hiz = self.enable_hiz;
        Self::sync_sky_zones_hook(&mut renderer, self.enable_sky_zones);
        let _ = renderer.set_quality(&ctx, self.quality);
        renderer.manual_exposure = self.manual_exposure;

        if self.is_orbiting() {
            let (eye, target) = self.title_pose(0.0);
            self.camera.look_at(eye, target);
        }

        let _ = renderer.sync_lod_world_budgeted(
            &ctx,
            &mut self.stream_world,
            &self.camera,
            self.sse_threshold,
            128,
            16.0,
        );

        let egui_state = Self::create_egui_state(&self.egui_ctx, &window);

        self.window = Some(window);
        self.ctx = Some(ctx);
        self.swapchain = Some(swapchain);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);
        self.last_frame = Instant::now();
        if self.is_playing() {
            self.set_cursor_locked(true);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        // Synchronize focus, pointer-enter/leave, and release events BEFORE egui forwarding so
        // held keys or RMB orbit never stick when egui consumes an event.
        match &event {
            WindowEvent::Focused(focused) => {
                self.window_focused = *focused;
                if *focused {
                    if self.is_playing() && !self.show_quick_tweaks {
                        self.set_cursor_locked(true);
                        self.enforce_window_cursor_state();
                    }
                } else {
                    self.set_cursor_locked(false);
                    self.rmb_down = false;
                    self.keys.clear();
                    self.reset_motion_state();
                }
            }
            WindowEvent::CursorEntered { .. } => {
                if self.cursor_locked && self.is_playing() {
                    self.ignore_next_mouse_delta = true;
                    self.last_cursor_pos = None;
                    self.enforce_window_cursor_state();
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.last_cursor_pos = None;
            }
            WindowEvent::KeyboardInput { event: ke, .. } if ke.state == ElementState::Released => {
                if let PhysicalKey::Code(code) = ke.physical_key {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state: ElementState::Released,
                ..
            } => {
                self.rmb_down = false;
                self.last_cursor_pos = None;
            }
            _ => {}
        }

        let cursor_for_game = self.cursor_locked && self.is_playing();
        let forward_to_egui = !(cursor_for_game
            && matches!(
                event,
                WindowEvent::MouseInput { .. }
                    | WindowEvent::CursorMoved { .. }
                    | WindowEvent::CursorEntered { .. }
                    | WindowEvent::CursorLeft { .. }
                    | WindowEvent::MouseWheel { .. }
                    | WindowEvent::Touch(_)
            ));

        let consumed_by_egui = if forward_to_egui {
            if let (Some(win), Some(es)) = (&self.window, &mut self.egui_state) {
                es.on_window_event(win, &event).consumed
            } else {
                false
            }
        } else {
            false
        };

        if matches!(event, WindowEvent::CloseRequested) {
            self.request_leave(LeaveWorld::Quit);
            if self.should_quit {
                event_loop.exit();
            }
            return;
        }
        if consumed_by_egui {
            match event {
                WindowEvent::Resized(new_size) => {
                    self.handle_resize(new_size.width, new_size.height);
                }
                WindowEvent::ScaleFactorChanged { .. } => {
                    self.sync_window_size();
                }
                WindowEvent::RedrawRequested => {
                    self.draw_frame();
                    if self.should_quit {
                        event_loop.exit();
                    }
                }
                WindowEvent::KeyboardInput { event: ref ke, .. }
                    if ke.state == ElementState::Pressed
                        && !ke.repeat
                        && matches!(ke.physical_key, PhysicalKey::Code(KeyCode::Escape))
                        && !self.egui_ctx.wants_keyboard_input() =>
                {
                    self.handle_escape();
                }
                _ => {}
            }
            return;
        }

        match event {
            WindowEvent::Resized(new_size) => {
                self.handle_resize(new_size.width, new_size.height);
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                self.sync_window_size();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let allow_look = self.window_focused
                    && self.is_playing()
                    && (self.cursor_locked
                        || (self.rmb_down && self.control_mode != ControlMode::Builder));
                if allow_look && !self.saw_device_mouse_motion {
                    if let Some((prev_x, prev_y)) = self.last_cursor_pos {
                        let dx = position.x - prev_x;
                        let dy = position.y - prev_y;
                        if let Some(delta) =
                            filter_mouse_delta(dx, dy, &mut self.ignore_next_mouse_delta)
                        {
                            self.look_delta_accum += delta;
                        }
                    }
                    self.last_cursor_pos = Some((position.x, position.y));
                } else {
                    self.last_cursor_pos = None;
                }
            }
            WindowEvent::MouseInput { button, state, .. } => {
                self.handle_mouse_input(button, state);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.is_playing() {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) / 30.0,
                    };
                    self.camera.adjust_speed(steps);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && event.state == ElementState::Pressed
                {
                    self.handle_key_pressed(code, event.repeat);
                    if self.is_playing() {
                        self.keys.insert(code);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.draw_frame();
                if self.should_quit {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if !self.window_focused || !self.is_playing() {
            return;
        }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let allow_look =
                self.cursor_locked || (self.rmb_down && self.control_mode != ControlMode::Builder);
            if !allow_look || !dx.is_finite() || !dy.is_finite() {
                return;
            }
            self.saw_device_mouse_motion = true;
            if let Some(delta) = filter_mouse_delta(dx, dy, &mut self.ignore_next_mouse_delta) {
                self.look_delta_accum += delta;
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let (Some(ctx), Some(mut sc), Some(mut ren)) =
            (self.ctx.take(), self.swapchain.take(), self.renderer.take())
        {
            ren.destroy(&ctx);
            sc.destroy(&ctx);
            drop(ctx);
        }
    }
}

impl InteractiveApp {
    fn create_egui_state(egui_ctx: &egui::Context, window: &Window) -> egui_winit::State {
        egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            None,
        )
    }

    #[inline]
    fn is_playing(&self) -> bool {
        !self.is_title_screen && !self.is_pause
    }

    #[inline]
    fn is_orbiting(&self) -> bool {
        self.is_title_screen && !self.is_pause
    }

    fn title_pose(&self, angle: f64) -> (DVec3, DVec3) {
        if self.world_spec != "showcase" {
            return compute_world_orbit_pose(self.stream_world.manifest(), angle);
        }
        // Keep the citadel clear of the left dock. Distant LOD landmarks skew the world bounds.
        let (s, c) = (0.32 + angle.sin() * 0.48).sin_cos();
        let eye = DVec3::new(175.0 * s, 65.0 + angle.sin() * 9.0, 175.0 * c);
        let target = DVec3::new(-48.0 * c, 31.0, 48.0 * s);
        (eye, target)
    }

    fn sync_sky_zones_hook(ren: &mut AetherisRenderer, enabled: bool) {
        ren.enable_sky_zones = enabled;
    }

    fn handle_resize(&mut self, width: u32, height: u32) {
        if width > 0
            && height > 0
            && let (Some(ctx), Some(sc), Some(ren)) =
                (&self.ctx, &mut self.swapchain, &mut self.renderer)
            && (sc.extent.width != width || sc.extent.height != height)
        {
            let _ = sc.recreate(ctx, width, height);
            let _ = ren.resize(ctx, sc.extent.width, sc.extent.height, sc.format);
        }
    }

    fn sync_window_size(&mut self) {
        if let Some(size) = self.window.as_ref().map(|win| win.inner_size()) {
            self.handle_resize(size.width, size.height);
        }
    }

    fn reset_motion_state(&mut self) {
        self.freecam_vel = DVec3::ZERO;
        self.look_delta_accum = DVec2::ZERO;
        self.look_pending = Vec2::ZERO;
        self.last_cursor_pos = None;
    }

    fn set_cursor_locked(&mut self, locked: bool) {
        let target = locked && self.window_focused && self.is_playing();
        let changed = self.cursor_locked != target;
        self.cursor_locked = target;
        if changed {
            self.last_cursor_pos = None;
            if target {
                self.ignore_next_mouse_delta = true;
                self.look_delta_accum = DVec2::ZERO;
                self.look_pending = Vec2::ZERO;
            } else {
                self.ignore_next_mouse_delta = false;
            }
        }
        if changed || target {
            self.enforce_window_cursor_state();
        }
    }

    fn enforce_window_cursor_state(&self) {
        let Some(win) = &self.window else {
            return;
        };
        if self.cursor_locked && self.is_playing() && self.window_focused {
            let _ = win
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
            win.set_cursor_visible(false);
        } else {
            let _ = win.set_cursor_grab(CursorGrabMode::None);
            win.set_cursor_visible(true);
        }
    }

    fn enter_gameplay(&mut self) {
        self.is_title_screen = false;
        self.is_pause = false;
        self.menu_state.page = MenuPage::Home;
        self.keys.clear();
        self.rmb_down = false;
        self.reset_motion_state();
        self.set_cursor_locked(!self.show_quick_tweaks);
    }

    fn handle_escape(&mut self) {
        if self.confirm_leave.take().is_some() {
            return;
        }
        if self.is_playing() {
            self.is_pause = true;
            self.is_title_screen = false;
            self.menu_state.page = MenuPage::Home;
            self.set_cursor_locked(false);
            self.rmb_down = false;
            self.keys.clear();
            self.reset_motion_state();
        } else if self.is_pause {
            if self.menu_state.page != MenuPage::Home {
                self.menu_state.page = MenuPage::Home;
            } else {
                self.enter_gameplay();
            }
        } else if self.is_title_screen && self.menu_state.page != MenuPage::Home {
            self.menu_state.page = MenuPage::Home;
        }
    }

    fn switch_mode(&mut self, mode: ControlMode) {
        if self.control_mode != mode {
            self.control_mode = mode;
            self.reset_motion_state();
            if mode == ControlMode::Explorer {
                self.player.vel = DVec3::ZERO;
                self.player.on_ground = false;
            }
            if mode == ControlMode::Builder {
                self.rmb_down = false;
            }
        }
    }

    fn ctrl_held(&self) -> bool {
        self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::ControlRight)
    }

    fn request_leave(&mut self, action: LeaveWorld) {
        if self.stream_world.edit_epoch() == self.saved_epoch {
            self.leave_world(action);
        } else if self.confirm_leave.is_none() {
            if self.is_playing() {
                self.handle_escape();
            }
            self.menu_status = None;
            self.confirm_leave = Some(action);
        }
    }

    fn leave_world(&mut self, action: LeaveWorld) {
        match action {
            LeaveWorld::Quit => self.should_quit = true,
            LeaveWorld::Load(spec, mode) => {
                self.pending_world_load = Some(spec);
                self.pending_enter_mode = mode;
            }
        }
    }

    fn save_edits(&mut self) -> bool {
        let Some(target) = self.stream_world.edits_path() else {
            self.menu_status = Some("Cannot save over a damaged overlay".into());
            self.builder_status = self.menu_status.clone();
            return false;
        };
        match self.stream_world.save_edits_to(target) {
            Ok(n) => {
                let msg = format!("Saved {n} brick(s) -> {}", target.display());
                self.builder_status = Some(msg.clone());
                self.menu_status = Some(msg);
                self.saved_epoch = self.stream_world.edit_epoch();
                true
            }
            Err(e) => {
                let msg = format!("Save failed: {e}");
                self.builder_status = Some(msg.clone());
                self.menu_status = Some(msg);
                false
            }
        }
    }

    fn start_mca_import(&mut self, save_dir: String, out_dir: String) {
        if self.mca_import_rx.is_some() {
            self.menu_status = Some("An .mca import is already running...".to_string());
            return;
        }
        let raw_save = PathBuf::from(&save_dir);
        let resolved_save = if !raw_save.join("region").is_dir()
            && raw_save.file_name().is_some_and(|n| n == "region")
        {
            raw_save.parent().map(Path::to_path_buf).unwrap_or(raw_save)
        } else {
            raw_save
        };
        let out_path = PathBuf::from(&out_dir);
        let (tx, rx) = mpsc::channel();
        self.mca_import_rx = Some(rx);
        self.menu_status = Some(format!(
            "Importing '{}' -> '{}' (background)...",
            resolved_save.display(),
            out_path.display()
        ));

        thread::spawn(move || {
            let res = convert_mca_dir_to_aeth(&resolved_save, &out_path);
            let _ = tx.send((out_dir, res));
        });
    }

    fn poll_background_import(&mut self) {
        let Some(ref rx) = self.mca_import_rx else {
            return;
        };
        match rx.try_recv() {
            Ok((out_dir, Ok(manifest))) => {
                self.mca_import_rx = None;
                self.available_worlds = scan_available_worlds();
                if !self.available_worlds.contains(&out_dir) {
                    self.available_worlds.push(out_dir.clone());
                }
                self.menu_status = Some(format!(
                    "Imported '{}' ({} blocks) -> {}",
                    manifest.name, manifest.total_blocks, out_dir
                ));
                if self.pending_world_load.is_none() {
                    self.request_leave(LeaveWorld::Load(out_dir, None));
                }
            }
            Ok((_, Err(e))) => {
                self.mca_import_rx = None;
                self.menu_status = Some(format!("Import failed: {e}"));
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.mca_import_rx = None;
                self.menu_status = Some("Import worker stopped unexpectedly".to_string());
            }
        }
    }

    fn add_current_waypoint(&mut self, name: String, subtitle: String, tag: String) {
        let cam = if self.is_title_screen {
            &self.saved_play_camera
        } else {
            &self.camera
        };
        let pos = cam.pos.to_array();
        let target = (cam.pos + cam.forward().as_dvec3() * 32.0).to_array();
        let bm = WorldBookmark {
            name: name.clone(),
            subtitle,
            tag,
            pos,
            target,
            default_mode: self.control_mode.label().to_string(),
        };
        self.world_bookmarks.push(bm);

        if let Some(dir) = self.stream_world.source_dir().map(Path::to_path_buf) {
            match save_world_bookmarks(&dir, &self.world_bookmarks) {
                Ok(()) => {
                    self.menu_status = Some(format!(
                        "Saved waypoint '{name}' -> {}/bookmarks.json",
                        dir.display()
                    ));
                }
                Err(e) => {
                    self.menu_status = Some(format!("Waypoint added in RAM (save failed: {e})"));
                }
            }
        } else {
            self.menu_status = Some(format!(
                "Added session waypoint '{name}' (open a .aeth dir to persist)"
            ));
        }
    }

    fn handle_key_pressed(&mut self, code: KeyCode, repeat: bool) {
        if code == KeyCode::Escape && !repeat {
            self.handle_escape();
            return;
        }
        if !self.is_playing() {
            return;
        }

        if !repeat {
            match code {
                KeyCode::F1 => self.switch_mode(ControlMode::Freecam),
                KeyCode::F2 => self.switch_mode(ControlMode::Explorer),
                KeyCode::F3 => self.show_f3 = !self.show_f3,
                KeyCode::F4 => self.switch_mode(ControlMode::Builder),
                KeyCode::F5 => {
                    self.show_quick_tweaks = !self.show_quick_tweaks;
                    if self.show_quick_tweaks {
                        self.set_cursor_locked(false);
                    } else if self.is_playing() {
                        self.set_cursor_locked(true);
                    }
                }
                KeyCode::KeyH => {
                    self.hud_hidden = !self.hud_hidden;
                    let msg = if self.hud_hidden {
                        "Photo Mode: HUD hidden (press H to restore)"
                    } else {
                        "HUD restored"
                    };
                    self.toast_message = Some((msg.to_string(), Instant::now()));
                }
                KeyCode::F12 => {
                    self.pending_screenshot = true;
                }
                KeyCode::Tab => self.set_cursor_locked(!self.cursor_locked),
                _ => {}
            }
        }

        if self.control_mode == ControlMode::Builder && !repeat {
            let slot = match code {
                KeyCode::Digit1 => Some(0),
                KeyCode::Digit2 => Some(1),
                KeyCode::Digit3 => Some(2),
                KeyCode::Digit4 => Some(3),
                KeyCode::Digit5 => Some(4),
                KeyCode::Digit6 => Some(5),
                KeyCode::Digit7 => Some(6),
                KeyCode::Digit8 => Some(7),
                KeyCode::Digit9 => Some(8),
                _ => None,
            };
            if let Some(idx) = slot {
                self.active_slot = idx;
            }

            if self.ctrl_held() {
                match code {
                    KeyCode::KeyZ => {
                        if let Some(n) = self.edit_history.undo(&mut self.stream_world) {
                            self.builder_status = Some(format!("Undo ({n} blocks)"));
                        }
                    }
                    KeyCode::KeyY => {
                        if let Some(n) = self.edit_history.redo(&mut self.stream_world) {
                            self.builder_status = Some(format!("Redo ({n} blocks)"));
                        }
                    }
                    KeyCode::KeyS => {
                        self.save_edits();
                    }
                    _ => {}
                }
            }
        }
    }

    fn handle_mouse_input(&mut self, button: MouseButton, state: ElementState) {
        if !self.is_playing() {
            return;
        }

        if button == MouseButton::Left
            && state == ElementState::Pressed
            && !self.cursor_locked
            && !self.show_quick_tweaks
            && !self.egui_ctx.is_pointer_over_area()
        {
            self.set_cursor_locked(true);
            return;
        }

        if self.control_mode == ControlMode::Builder {
            if state != ElementState::Pressed {
                return;
            }
            if !self.cursor_locked && self.egui_ctx.is_pointer_over_area() {
                return;
            }
            let hit = raycast_voxel(
                &mut self.stream_world,
                self.camera.pos,
                self.camera.forward().as_dvec3(),
                96.0,
                false,
            );
            let Some(hit) = hit else {
                return;
            };
            match button {
                MouseButton::Left => {
                    let coords =
                        collect_brush_coords(hit.block, self.brush_shape, self.brush_radius);
                    let edits: Vec<([i64; 3], BlockId)> =
                        coords.into_iter().map(|c| (c, BlockId::AIR)).collect();
                    let changes = self.stream_world.apply_block_edits(&edits);
                    let count = changes.len();
                    self.edit_history.push(EditAction { changes });
                    self.builder_status = Some(format!("Broke {count} block(s)"));
                }
                MouseButton::Right => {
                    let mat = self.hotbar[self.active_slot];
                    let coords =
                        collect_brush_coords(hit.place, self.brush_shape, self.brush_radius);
                    let edits: Vec<([i64; 3], BlockId)> =
                        coords.into_iter().map(|c| (c, mat)).collect();
                    let changes = self.stream_world.apply_block_edits(&edits);
                    let count = changes.len();
                    self.edit_history.push(EditAction { changes });
                    let name = self.stream_world.registry().get(mat).name.clone();
                    self.builder_status = Some(format!("Placed {count}x {name}"));
                }
                MouseButton::Middle => {
                    self.hotbar[self.active_slot] = hit.block_id;
                    let name = self.stream_world.registry().get(hit.block_id).name.clone();
                    self.builder_status = Some(format!("Picked {name} [{}]", hit.block_id.0));
                }
                _ => {}
            }
        } else if button == MouseButton::Right {
            self.rmb_down = state == ElementState::Pressed;
            self.last_cursor_pos = None;
        }
    }

    fn process_pending_reloads(&mut self) {
        self.poll_background_import();

        let world_req = self.pending_world_load.take();
        let enter_mode = self.pending_enter_mode.take();
        let rpack_req = self.pending_rpack_reload;
        self.pending_rpack_reload = false;
        if world_req.is_none() && !rpack_req {
            return;
        }
        if self.window.is_none() || self.ctx.is_none() || self.swapchain.is_none() {
            return;
        }

        if let Some(ref spec) = world_req {
            match load_stream_world(spec) {
                Ok(new_world) => {
                    self.saved_epoch = new_world.edit_epoch();
                    self.stream_world = new_world;
                    self.world_spec = spec.clone();
                    self.menu_state.custom_world_path = spec.clone();

                    let default_cam = default_spawn_pos_for_world(spec, &self.stream_world);
                    if spec == "flat" || spec == "flat_sandbox" {
                        self.camera.look_at(default_cam, DVec3::new(0.0, 1.0, 0.0));
                    } else {
                        self.camera.pos = default_cam;
                        self.camera.yaw = -42.0_f32.to_radians();
                        self.camera.pitch = -14.0_f32.to_radians();
                    }
                    self.saved_play_camera = self.camera.clone();

                    self.world_bookmarks = match self.stream_world.source_dir() {
                        Some(dir) => load_world_bookmarks(dir).unwrap_or_default(),
                        None => builtin_bookmarks(spec),
                    };

                    self.edit_history.clear();
                    self.clipboard = None;
                    self.pos1 = None;
                    self.pos2 = None;
                    self.player = PlayerPhysics::default();
                    self.hotbar = build_default_hotbar(&self.stream_world);
                    self.last_target_hit = None;
                    self.builder_status = None;
                    if let Some(mode) = enter_mode {
                        self.switch_mode(mode);
                    }
                    self.available_worlds = scan_available_worlds();
                    if !self.available_worlds.contains(spec) {
                        self.available_worlds.push(spec.clone());
                    }

                    // Enter directly into the loaded world so Singleplayer/Create Flat plays right away.
                    self.enter_gameplay();

                    self.menu_status = Some(format!(
                        "Loaded '{}' ({} blocks)",
                        self.stream_world.manifest().name,
                        self.stream_world.manifest().total_blocks
                    ));
                }
                Err(e) => {
                    self.menu_status = Some(format!("Failed to load '{spec}': {e}"));
                    if !rpack_req {
                        return;
                    }
                }
            }
        }

        let (Some(win), Some(ctx), Some(sc)) = (&self.window, &self.ctx, &self.swapchain) else {
            return;
        };

        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        if let Some(mut old_ren) = self.renderer.take() {
            old_ren.destroy(ctx);
        }

        match AetherisRenderer::new(
            ctx,
            sc.extent.width,
            sc.extent.height,
            false,
            sc.format,
            self.stream_world.registry(),
            self.preset,
            self.resource_pack.as_deref(),
        ) {
            Ok(mut new_ren) => {
                new_ren.enable_hiz = self.enable_hiz;
                Self::sync_sky_zones_hook(&mut new_ren, self.enable_sky_zones);
                let _ = new_ren.set_quality(ctx, self.quality);
                new_ren.manual_exposure = self.manual_exposure;
                let _ = new_ren.sync_lod_world_budgeted(
                    ctx,
                    &mut self.stream_world,
                    &self.camera,
                    self.sse_threshold,
                    128,
                    16.0,
                );
                self.renderer = Some(new_ren);
                // Reset egui context & state so the fresh EguiVkRenderer receives font atlas deltas.
                self.egui_ctx = egui::Context::default();
                self.egui_state = Some(Self::create_egui_state(&self.egui_ctx, win));
                self.enforce_window_cursor_state();
                if rpack_req && world_req.is_none() {
                    let msg = match &self.resource_pack {
                        Some(p) => format!("Applied resource pack: {}", p.display()),
                        None => "Cleared resource pack (built-in LabPBR)".to_string(),
                    };
                    self.menu_status = Some(msg);
                }
            }
            Err(e) => {
                self.menu_status = Some(format!("Renderer init failed: {e}"));
            }
        }
    }

    fn update_movement_and_sun(&mut self, dt: f32) {
        if self.cycle_sun {
            let speed = self.sun_cycle_speed.clamp(0.0, 5.0);
            self.sun_azim_deg = (self.sun_azim_deg + 10.0 * speed * dt).rem_euclid(360.0);
            self.sun_cycle_phase =
                (self.sun_cycle_phase + 0.08 * speed * dt).rem_euclid(std::f32::consts::TAU);
            self.sun_elev_deg = 28.0 + 46.0 * self.sun_cycle_phase.sin();
        }

        if self.is_orbiting() {
            self.orbit_time += dt as f64;
            let angle = self.orbit_time * TITLE_ORBIT_ANGULAR_SPEED;
            let (eye, target) = self.title_pose(angle);
            self.camera.look_at(eye, target);
            return;
        }

        if !self.is_playing() {
            self.reset_motion_state();
            return;
        }

        let sens = 0.0022_f64;
        if self.look_delta_accum.length_squared() > 0.0 {
            let dx = self
                .look_delta_accum
                .x
                .clamp(-MOUSE_DELTA_SPIKE_CLAMP, MOUSE_DELTA_SPIKE_CLAMP);
            let dy = self
                .look_delta_accum
                .y
                .clamp(-MOUSE_DELTA_SPIKE_CLAMP, MOUSE_DELTA_SPIKE_CLAMP);
            self.look_pending.x += (dx * sens) as f32;
            self.look_pending.y += (-dy * sens) as f32;
            self.look_delta_accum = DVec2::ZERO;
        }
        if self.look_pending.length_squared() > 0.0 {
            let look_alpha = 1.0 - (-LOOK_SMOOTH_RESPONSE_HZ * dt).exp();
            let step = if self.look_pending.length_squared() < 1e-10 {
                std::mem::take(&mut self.look_pending)
            } else {
                let s = self.look_pending * look_alpha;
                self.look_pending -= s;
                s
            };
            apply_camera_look_delta(&mut self.camera, step.x, step.y);
        }

        let ctrl_held = self.ctrl_held();
        match self.control_mode {
            ControlMode::Freecam | ControlMode::Builder => {
                // Avoid moving backwards while pressing Ctrl+S to save in Builder mode.
                let skip_wasd = self.control_mode == ControlMode::Builder && ctrl_held;
                let mut dir = Vec3::ZERO;
                if !skip_wasd {
                    if self.keys.contains(&KeyCode::KeyW) {
                        dir += self.camera.forward();
                    }
                    if self.keys.contains(&KeyCode::KeyS) {
                        dir -= self.camera.forward();
                    }
                    if self.keys.contains(&KeyCode::KeyD) {
                        dir += self.camera.right();
                    }
                    if self.keys.contains(&KeyCode::KeyA) {
                        dir -= self.camera.right();
                    }
                    if self.keys.contains(&KeyCode::Space) {
                        dir += Vec3::Y;
                    }
                    if self.keys.contains(&KeyCode::ShiftLeft) {
                        dir -= Vec3::Y;
                    }
                }
                let boost = if ctrl_held { 4.0_f64 } else { 1.0_f64 };
                let target_vel = if dir.length_squared() > 1e-8 {
                    dir.normalize().as_dvec3() * (self.camera.move_speed as f64 * boost)
                } else {
                    DVec3::ZERO
                };
                self.freecam_vel = step_freecam_velocity(self.freecam_vel, target_vel, dt);
                self.camera.pos += self.freecam_vel * (dt as f64);
            }
            ControlMode::Explorer => {
                let mut move_fwd = 0.0_f64;
                let mut move_right = 0.0_f64;
                if self.keys.contains(&KeyCode::KeyW) {
                    move_fwd += 1.0;
                }
                if self.keys.contains(&KeyCode::KeyS) {
                    move_fwd -= 1.0;
                }
                if self.keys.contains(&KeyCode::KeyD) {
                    move_right += 1.0;
                }
                if self.keys.contains(&KeyCode::KeyA) {
                    move_right -= 1.0;
                }
                let jump = self.keys.contains(&KeyCode::Space);
                let sprint = self.keys.contains(&KeyCode::ShiftLeft) || ctrl_held;
                self.player.step_explorer(
                    &mut self.stream_world,
                    &mut self.camera,
                    move_fwd,
                    move_right,
                    jump,
                    sprint,
                    dt as f64,
                );
            }
        }

        if self.keys.contains(&KeyCode::KeyQ) {
            self.sun_elev_deg = (self.sun_elev_deg - 25.0 * dt).clamp(-10.0, 85.0);
        }
        if self.keys.contains(&KeyCode::KeyE) {
            self.sun_elev_deg = (self.sun_elev_deg + 25.0 * dt).clamp(-10.0, 85.0);
        }
    }

    fn draw_frame(&mut self) {
        self.process_pending_reloads();

        let now = Instant::now();
        let elapsed = now - self.last_frame;
        self.last_frame = now;
        let raw_ms = elapsed.as_secs_f64() * 1000.0;
        let raw_dt = elapsed.as_secs_f32();
        let dt = clamp_frame_dt(raw_dt);

        if self.frames_rendered >= 1 {
            if self.frame_history.len() >= FRAME_RING_CAPACITY {
                self.frame_history.pop_front();
            }
            self.frame_history.push_back(raw_ms);
        }
        let inst_fps = 1.0 / (raw_dt.max(DT_MIN_SEC) as f64);
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;

        self.update_movement_and_sun(dt);

        if self.is_playing() && (self.show_f3 || self.control_mode == ControlMode::Builder) {
            self.last_target_hit = raycast_voxel(
                &mut self.stream_world,
                self.camera.pos,
                self.camera.forward().as_dvec3(),
                96.0,
                false,
            );
        } else {
            self.last_target_hit = None;
        }

        self.sync_window_size();
        let cursor_for_game = self.cursor_locked && self.is_playing();

        let (raw_input, snap, live_p99_ms, gpu_name, budgets) = {
            let (Some(win), Some(ctx), Some(sc), Some(ren), Some(es)) = (
                &self.window,
                &self.ctx,
                &self.swapchain,
                &mut self.renderer,
                &mut self.egui_state,
            ) else {
                return;
            };

            if self.stream_world.has_dirty_nodes() {
                let dirty = self.stream_world.take_dirty_nodes();
                ren.invalidate_lod_nodes(&dirty);
            }
            ren.enable_hiz = self.enable_hiz;
            Self::sync_sky_zones_hook(ren, self.enable_sky_zones);
            let _ = ren.sync_lod_world_budgeted(
                ctx,
                &mut self.stream_world,
                &self.camera,
                self.sse_threshold,
                24,
                1.2,
            );

            let mut raw_input = es.take_egui_input(win);
            if cursor_for_game {
                raw_input.events.retain(|ev| {
                    !matches!(
                        ev,
                        egui::Event::PointerMoved(_)
                            | egui::Event::PointerButton { .. }
                            | egui::Event::MouseWheel { .. }
                            | egui::Event::Touch { .. }
                    )
                });
                raw_input.events.push(egui::Event::PointerGone);
            }
            let rss_mib = bytes_to_mib(read_process_rss_bytes());
            let brick_cache_ram_mib =
                bytes_to_mib(self.stream_world.brick_cache_ram_bytes() as u64);
            let live_p99_ms = if self.frame_history.is_empty() {
                raw_ms
            } else {
                let slice = self.frame_history.make_contiguous();
                compute_frame_timing_stats(slice).p99_ms
            };
            let gpu_name = ctx.gpu_name.clone();
            let budgets = ctx.memory_budgets.clone();
            let snap = TelemetrySnapshot {
                gpu_name: gpu_name.clone(),
                resolution: [sc.extent.width, sc.extent.height],
                frames_rendered: self.frames_rendered,
                fps: self.fps_smooth,
                frame_time_ms: raw_ms,
                gpu_frame_ms: self.last_stats.gpu_frame_ms,
                rss_mib,
                world_ram_mib: brick_cache_ram_mib,
                brick_cache_ram_mib,
                vram_allocated_mib: bytes_to_mib(self.last_stats.vram.allocator_used_bytes),
                vram_mega_buffer_mib: self.last_stats.vram_mega_buffer_mib,
                vram_driver_usage_mib: bytes_to_mib(self.last_stats.vram.driver_usage_bytes),
                vram_driver_budget_mib: bytes_to_mib(self.last_stats.vram.driver_budget_bytes),
                bricks_loaded: self.stream_world.manifest().lod_counts[0],
                bricks_uniform: 0,
                bricks_paletted: 0,
                lod_nodes_resident: ren.resident_node_count(),
                gpu_meshes_total: self.last_stats.gpu_meshes_total,
                gpu_meshes_visible: self.last_stats.gpu_meshes_visible,
                gpu_meshes_culled: self.last_stats.gpu_meshes_culled,
                triangles: self.last_stats.triangles,
                draw_calls: self.last_stats.draw_calls,
                camera_pos: self.camera.pos.to_array(),
                sun_elevation_deg: self.sun_elev_deg,
                sun_azimuth_deg: self.sun_azim_deg,
            };
            (raw_input, snap, live_p99_ms, gpu_name, budgets)
        };

        let mut sun_el = self.sun_elev_deg;
        let mut sun_az = self.sun_azim_deg;
        let mut cycle_sun = self.cycle_sun;
        let mut sun_cycle_speed = self.sun_cycle_speed;
        let mut speed = self.camera.move_speed;
        let mut sse = self.sse_threshold;
        let mut hiz = self.enable_hiz;
        let mut sky_zones = self.enable_sky_zones;
        let mut preset = self.preset;
        let mut quality = self.quality;
        let mut manual_exp = self.manual_exposure;
        let mut clouds_on = quality.cloud_steps > 0;
        let mut cloud_band_y = self.cloud_band_y;
        let mut bloom_strength = self.bloom_strength;
        let mut fov_y_deg = self.camera.fov_y_deg;
        let mut mode_copy = self.control_mode;

        let mut menu_action = MenuAction::None;
        let mut req_set_pos1 = false;
        let mut req_set_pos2 = false;
        let mut req_fill = false;
        let mut req_copy = false;
        let mut req_rotate = false;
        let mut req_paste = false;
        let mut req_undo = false;
        let mut req_redo = false;
        let mut req_save_edits = false;

        let manifest = self.stream_world.manifest().clone();
        let world_name = manifest.name.clone();
        let world_has_source_dir = self.stream_world.source_dir().is_some();
        let world_spawn_bookmark = build_world_spawn_bookmark(&self.world_spec, &self.stream_world);
        let edited_bricks = self.stream_world.edited_brick_count();
        let target_hit = self.last_target_hit.clone();
        let target_mat_name = target_hit
            .as_ref()
            .map(|h| self.stream_world.registry().get(h.block_id).name.clone());
        let current_waypoint_pos = if self.is_title_screen {
            self.saved_play_camera.pos.to_array()
        } else {
            self.camera.pos.to_array()
        };

        if let Some((_, ts)) = &self.toast_message
            && ts.elapsed() > Duration::from_secs_f32(2.6)
        {
            self.toast_message = None;
        }
        let active_toast = self.toast_message.as_ref().map(|(m, _)| m.clone());

        let in_menu = !self.is_playing();
        let mut save_and_leave = false;
        let mut discard = false;
        let mut cancel = false;
        let full_output = self.egui_ctx.run(raw_input, |egui_ctx| {
            if let Some(action) = &self.confirm_leave {
                egui::Modal::new(egui::Id::new("unsaved_edits")).show(egui_ctx, |ui| {
                    ui.set_max_width(360.0);
                    ui.heading("Unsaved edits");
                    ui.label(match action {
                        LeaveWorld::Quit => "Save your changes before quitting?",
                        LeaveWorld::Load(..) => "Save your changes before switching worlds?",
                    });
                    if let Some(message) = &self.menu_status {
                        ui.label(message);
                    }
                    ui.horizontal(|ui| {
                        save_and_leave = ui.button("Save").clicked();
                        discard = ui.button("Discard").clicked();
                        cancel = ui.button("Cancel").clicked();
                    });
                });
            } else if in_menu {
                self.menu_state.enable_sky_zones = sky_zones;
                let mut mctx = MenuContext {
                    is_title_screen: self.is_title_screen,
                    is_pause: self.is_pause,
                    gpu_name: &gpu_name,
                    fps_smooth: self.fps_smooth,
                    world_name: &world_name,
                    world_spec: &self.world_spec,
                    world_total_blocks: manifest.total_blocks,
                    world_bounds_min: manifest.bounds_min,
                    world_bounds_max: manifest.bounds_max,
                    world_lod0_bricks: manifest.lod_counts[0],
                    world_has_source_dir,
                    world_spawn_bookmark: &world_spawn_bookmark,
                    world_bookmarks: &self.world_bookmarks,
                    edited_bricks,
                    available_worlds: &self.available_worlds,
                    has_resource_pack: self.resource_pack.is_some(),
                    import_in_progress: self.mca_import_rx.is_some(),
                    current_waypoint_pos,
                    control_mode: &mut mode_copy,
                    preset: &mut preset,
                    quality: &mut quality,
                    clouds_on: &mut clouds_on,
                    cloud_band_y: &mut cloud_band_y,
                    bloom_strength: &mut bloom_strength,
                    fov_y_deg: &mut fov_y_deg,
                    manual_exposure: &mut manual_exp,
                    sun_elev_deg: &mut sun_el,
                    sun_azim_deg: &mut sun_az,
                    cycle_sun: &mut cycle_sun,
                    sun_cycle_speed: &mut sun_cycle_speed,
                    sse_threshold: &mut sse,
                    enable_hiz: &mut hiz,
                    fly_speed: &mut speed,
                    status_message: self.menu_status.as_deref(),
                };
                menu_action = draw_menu(egui_ctx, &mut self.menu_state, &mut mctx);
                sky_zones = self.menu_state.enable_sky_zones;
            } else if !self.hud_hidden {
                if self.show_f3 {
                    let _ = draw_f3_overlay(
                        egui_ctx,
                        &snap,
                        &budgets,
                        live_p99_ms,
                        &world_name,
                        self.control_mode,
                        &self.camera,
                        self.sun_elev_deg,
                        self.sun_azim_deg,
                        self.preset,
                        &quality,
                        edited_bricks,
                        target_hit.as_ref(),
                        target_mat_name.as_deref(),
                    );
                }

                if self.show_quick_tweaks {
                    egui::Window::new("Quick Environment & Quality [F5]")
                        .anchor(egui::Align2::LEFT_BOTTOM, [12.0, -14.0])
                        .resizable(false)
                        .show(egui_ctx, |ui| {
                            draw_quality_controls(
                                ui,
                                &mut preset,
                                &mut quality,
                                &mut clouds_on,
                                &mut cloud_band_y,
                                &mut bloom_strength,
                                &mut fov_y_deg,
                                &mut sky_zones,
                                &mut manual_exp,
                                &mut sun_el,
                                &mut sun_az,
                                &mut cycle_sun,
                                &mut sun_cycle_speed,
                                &mut sse,
                                &mut hiz,
                                &mut speed,
                            );
                        });
                }

                if self.control_mode == ControlMode::Builder {
                    draw_crosshair(egui_ctx, target_hit.is_some());
                    draw_builder_hotbar(
                        egui_ctx,
                        &self.hotbar,
                        &mut self.active_slot,
                        self.stream_world.registry(),
                    );

                    let panel_y = if self.show_f3 { 132.0 } else { 12.0 };
                    egui::Window::new("Builder Tools [F4]")
                        .anchor(egui::Align2::RIGHT_TOP, [-12.0, panel_y])
                        .constrain(true)
                        .default_width(276.0)
                        .resizable(false)
                        .show(egui_ctx, |ui| {
                            if let (Some(hit), Some(name)) = (&target_hit, &target_mat_name) {
                                ui.label(format!(
                                    "Target: {name} ({}, {}, {})",
                                    hit.block[0], hit.block[1], hit.block[2]
                                ));
                            } else {
                                ui.label("Target: (none)");
                            }
                            ui.small(if self.cursor_locked {
                                "LMB Break | RMB Place | MMB Pick | Tab Unlock"
                            } else {
                                "Tab: Lock Look | LMB Break | RMB Place | MMB Pick"
                            });

                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Brush:");
                                for (shape, label) in [
                                    (BrushShape::Single, "Single"),
                                    (BrushShape::Cube, "Cube"),
                                    (BrushShape::Sphere, "Sphere"),
                                ] {
                                    if ui
                                        .selectable_label(self.brush_shape == shape, label)
                                        .clicked()
                                    {
                                        self.brush_shape = shape;
                                    }
                                }
                            });
                            if self.brush_shape != BrushShape::Single {
                                let mut r = self.brush_radius as i32;
                                ui.add(egui::Slider::new(&mut r, 1..=5).text("Radius"));
                                self.brush_radius = r as i64;
                            }

                            ui.separator();
                            ui.horizontal(|ui| {
                                if ui.button("Set Pos1").clicked() {
                                    req_set_pos1 = true;
                                }
                                if ui.button("Set Pos2").clicked() {
                                    req_set_pos2 = true;
                                }
                            });
                            ui.small(format!("P1: {:?} | P2: {:?}", self.pos1, self.pos2));

                            ui.horizontal(|ui| {
                                if ui.button("Fill").clicked() {
                                    req_fill = true;
                                }
                                if ui.button("Copy").clicked() {
                                    req_copy = true;
                                }
                                if ui.button("Rotate 90°").clicked() {
                                    req_rotate = true;
                                }
                                if ui.button("Paste").clicked() {
                                    req_paste = true;
                                }
                            });

                            ui.horizontal(|ui| {
                                if ui
                                    .button(format!("Undo ({})", self.edit_history.undo_len()))
                                    .clicked()
                                {
                                    req_undo = true;
                                }
                                if ui
                                    .button(format!("Redo ({})", self.edit_history.redo_len()))
                                    .clicked()
                                {
                                    req_redo = true;
                                }
                                if ui.button("Save Edits").clicked() {
                                    req_save_edits = true;
                                }
                            });

                            ui.separator();
                            ui.horizontal(|ui| {
                                let label = if self.show_palette {
                                    "Hide Block Palette"
                                } else {
                                    "Block Palette"
                                };
                                if ui.button(label).clicked() {
                                    self.show_palette = !self.show_palette;
                                }
                            });
                            if self.show_palette {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.palette_filter)
                                        .desired_width(250.0)
                                        .hint_text("Search block material..."),
                                );
                                let q = self.palette_filter.trim().to_ascii_lowercase();
                                egui::ScrollArea::vertical()
                                    .max_height(150.0)
                                    .show(ui, |ui| {
                                        for mat in self.stream_world.registry().iter() {
                                            if mat.id.is_air() {
                                                continue;
                                            }
                                            if !q.is_empty()
                                                && !mat.name.to_ascii_lowercase().contains(&q)
                                            {
                                                continue;
                                            }
                                            let selected = self.hotbar[self.active_slot] == mat.id;
                                            if ui
                                                .selectable_label(
                                                    selected,
                                                    format!("[{}] {}", mat.id.0, mat.name),
                                                )
                                                .clicked()
                                            {
                                                self.hotbar[self.active_slot] = mat.id;
                                                self.builder_status = Some(format!(
                                                    "Slot {} = {} [{}]",
                                                    self.active_slot + 1,
                                                    mat.name,
                                                    mat.id.0
                                                ));
                                            }
                                        }
                                    });
                            }

                            if let Some(ref msg) = self.builder_status {
                                ui.separator();
                                ui.colored_label(egui::Color32::LIGHT_GREEN, msg);
                            }
                        });
                } else if self.control_mode == ControlMode::Explorer {
                    draw_crosshair(egui_ctx, false);
                }
            }

            if let Some(ref toast) = active_toast {
                egui::Area::new(egui::Id::new("aetheris_toast"))
                    .anchor(egui::Align2::CENTER_TOP, [0.0, 18.0])
                    .interactable(false)
                    .show(egui_ctx, |ui| {
                        egui::Frame::NONE
                            .fill(egui::Color32::from_rgba_unmultiplied(14, 20, 28, 224))
                            .stroke(egui::Stroke::new(
                                1.0_f32,
                                egui::Color32::from_rgb(86, 198, 232),
                            ))
                            .corner_radius(egui::CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(toast)
                                        .size(12.5)
                                        .color(egui::Color32::from_rgb(220, 244, 255)),
                                );
                            });
                    });
            }
        });

        // Apply deferred state mutations cleanly outside egui borrow scope.
        quality.cloud_steps = if clouds_on {
            preset.config().cloud_steps.max(16)
        } else {
            0
        };
        let quality_changed = quality != self.quality || preset != self.preset;
        if quality_changed {
            self.preset = preset;
            self.quality = quality;
        }
        self.cloud_band_y = cloud_band_y;
        self.bloom_strength = bloom_strength;
        self.camera.fov_y_deg = fov_y_deg.clamp(20.0, 120.0);
        self.manual_exposure = manual_exp;
        if !self.cycle_sun && cycle_sun {
            self.sun_cycle_phase = ((sun_el - 28.0) / 46.0).clamp(-1.0, 1.0).asin();
        }
        self.sun_elev_deg = sun_el;
        self.sun_azim_deg = sun_az;
        self.cycle_sun = cycle_sun;
        self.sun_cycle_speed = sun_cycle_speed;
        self.camera.move_speed = speed;
        self.sse_threshold = sse;
        self.enable_hiz = hiz;
        self.enable_sky_zones = sky_zones;
        self.menu_state.enable_sky_zones = sky_zones;
        if mode_copy != self.control_mode {
            self.switch_mode(mode_copy);
        }

        if self.menu_state.clear_resource_pack {
            self.menu_state.clear_resource_pack = false;
            self.resource_pack = None;
            self.menu_state.resource_pack_input.clear();
            self.pending_rpack_reload = true;
        } else if self.menu_state.apply_resource_pack {
            self.menu_state.apply_resource_pack = false;
            let trimmed = self.menu_state.resource_pack_input.trim();
            if trimmed.is_empty() {
                self.resource_pack = None;
                self.pending_rpack_reload = true;
            } else {
                let p = PathBuf::from(trimmed);
                if p.is_dir() {
                    self.resource_pack = Some(p);
                    self.pending_rpack_reload = true;
                } else {
                    self.menu_status = Some(format!(
                        "Resource pack directory not found: {}",
                        p.display()
                    ));
                }
            }
        }

        if cancel {
            self.confirm_leave = None;
        } else if (discard || (save_and_leave && self.save_edits()))
            && let Some(action) = self.confirm_leave.take()
        {
            self.leave_world(action);
        }

        match menu_action {
            MenuAction::None => {}
            MenuAction::Resume => {
                if self.is_title_screen {
                    self.camera = self.saved_play_camera.clone();
                }
                self.enter_gameplay();
            }
            MenuAction::ReturnToTitle => {
                if !self.is_title_screen {
                    self.saved_play_camera = self.camera.clone();
                }
                self.is_title_screen = true;
                self.is_pause = false;
                self.menu_state.page = MenuPage::Home;
                self.set_cursor_locked(false);
                self.rmb_down = false;
                self.keys.clear();
                self.reset_motion_state();
            }
            MenuAction::LoadWorld(spec) => {
                self.request_leave(LeaveWorld::Load(spec, None));
            }
            MenuAction::CreateFlatWorld => {
                self.request_leave(LeaveWorld::Load("flat".into(), Some(ControlMode::Builder)));
            }
            MenuAction::ImportMca { save_dir, out_dir } => {
                self.start_mca_import(save_dir, out_dir);
            }
            MenuAction::Teleport { pos, target, mode } => {
                self.camera
                    .look_at(DVec3::from_array(pos), DVec3::from_array(target));
                self.saved_play_camera = self.camera.clone();
                self.switch_mode(mode);
                self.player.vel = DVec3::ZERO;
                self.player.on_ground = false;
                self.reset_motion_state();
                self.enter_gameplay();
                self.menu_status = Some("Teleported to waypoint".to_string());
            }
            MenuAction::AddCurrentWaypoint {
                name,
                subtitle,
                tag,
            } => {
                self.add_current_waypoint(name, subtitle, tag);
            }
            MenuAction::SaveEdits => {
                self.save_edits();
            }
            MenuAction::Quit => self.request_leave(LeaveWorld::Quit),
        }

        if req_set_pos1 {
            let coord = target_hit
                .as_ref()
                .map(|h| h.block)
                .unwrap_or_else(|| cam_block_coord(&self.camera));
            self.pos1 = Some(coord);
            self.builder_status = Some(format!("Pos1 = {:?}", coord));
        }
        if req_set_pos2 {
            let coord = target_hit
                .as_ref()
                .map(|h| h.block)
                .unwrap_or_else(|| cam_block_coord(&self.camera));
            self.pos2 = Some(coord);
            self.builder_status = Some(format!("Pos2 = {:?}", coord));
        }
        if req_fill {
            self.execute_fill();
        }
        if req_copy {
            self.execute_copy();
        }
        if req_rotate {
            if let Some(ref mut clip) = self.clipboard {
                clip.rotate_y_90();
                self.builder_status = Some(format!("Rotated clipboard -> {:?}", clip.size));
            } else {
                self.builder_status = Some("Clipboard is empty".to_string());
            }
        }
        if req_paste {
            let origin = target_hit
                .as_ref()
                .map(|h| h.place)
                .or(self.pos1)
                .unwrap_or_else(|| cam_block_coord(&self.camera));
            if let Some(ref clip) = self.clipboard {
                let action = clip.paste_into(&mut self.stream_world, origin);
                let count = action.changes.len();
                self.edit_history.push(action);
                self.builder_status = Some(format!("Pasted {count} block(s) at {:?}", origin));
            } else {
                self.builder_status = Some("Clipboard is empty".to_string());
            }
        }
        if req_undo && let Some(n) = self.edit_history.undo(&mut self.stream_world) {
            self.builder_status = Some(format!("Undo ({n} blocks)"));
        }
        if req_redo && let Some(n) = self.edit_history.redo(&mut self.stream_world) {
            self.builder_status = Some(format!("Redo ({n} blocks)"));
        }
        if req_save_edits {
            self.save_edits();
        }

        let cursor_for_game = self.cursor_locked && self.is_playing();
        let enforce_hidden_cursor = cursor_for_game && self.window_focused;

        let (Some(win), Some(ctx), Some(sc), Some(ren), Some(es)) = (
            &self.window,
            &self.ctx,
            &mut self.swapchain,
            &mut self.renderer,
            &mut self.egui_state,
        ) else {
            return;
        };
        if quality_changed {
            let _ = ren.set_quality(ctx, self.quality);
        }
        ren.cloud_band_y = self.cloud_band_y;
        ren.bloom_strength = self.bloom_strength;
        ren.manual_exposure = self.manual_exposure;

        let mut platform_output = full_output.platform_output;
        if cursor_for_game {
            platform_output.cursor_icon = egui::CursorIcon::None;
        }
        es.handle_platform_output(win, platform_output);
        if enforce_hidden_cursor {
            win.set_cursor_visible(false);
        }
        let ppp = full_output.pixels_per_point;
        let prims = self.egui_ctx.tessellate(full_output.shapes, ppp);
        let sun_dir = sun_dir_from_angles(self.sun_elev_deg, self.sun_azim_deg);

        match ren.render_frame_windowed(
            ctx,
            sc,
            &self.camera,
            sun_dir,
            dt,
            ppp,
            &prims,
            &full_output.textures_delta,
        ) {
            Ok((needs_resize, stats)) => {
                self.last_stats = stats;
                self.frames_rendered += 1;
                if self.pending_screenshot {
                    self.pending_screenshot = false;
                    let width = ren.width;
                    let height = ren.height;
                    match ren.capture_viewport_rgba(ctx) {
                        Ok(rgba) => {
                            let out_path = default_screenshot_path();
                            match crate::save_png(&out_path, width, height, &rgba) {
                                Ok(()) => {
                                    self.toast_message = Some((
                                        format!("Saved screenshot: {}", out_path.display()),
                                        Instant::now(),
                                    ));
                                }
                                Err(e) => {
                                    self.toast_message =
                                        Some((format!("Screenshot failed: {e}"), Instant::now()));
                                }
                            }
                        }
                        Err(e) => {
                            self.toast_message =
                                Some((format!("Capture failed: {e}"), Instant::now()));
                        }
                    }
                }
                if needs_resize {
                    let size = win.inner_size();
                    if size.width > 0 && size.height > 0 {
                        let _ = sc.recreate(ctx, size.width, size.height);
                        let _ = ren.resize(ctx, sc.extent.width, sc.extent.height, sc.format);
                    }
                }
            }
            Err(e) => {
                eprintln!("render_frame_windowed error: {e}");
                if e.contains("lost") || e.contains("DEVICE_LOST") {
                    self.should_quit = true;
                }
            }
        }
    }

    fn execute_fill(&mut self) {
        let (Some(p1), Some(p2)) = (self.pos1, self.pos2) else {
            self.builder_status = Some("Set Pos1 and Pos2 first".to_string());
            return;
        };
        let Some(vol) = region_volume(p1, p2) else {
            return;
        };
        if vol > MAX_FILL_CLIPBOARD_BLOCKS {
            self.builder_status = Some(format!(
                "Fill volume {vol} exceeds cap {MAX_FILL_CLIPBOARD_BLOCKS}"
            ));
            return;
        }
        let mat = self.hotbar[self.active_slot];
        let changes = self.stream_world.fill_box(p1, p2, mat);
        let count = changes.len();
        self.edit_history.push(EditAction { changes });
        self.builder_status = Some(format!("Filled {count} block(s)"));
    }

    fn execute_copy(&mut self) {
        let (Some(p1), Some(p2)) = (self.pos1, self.pos2) else {
            self.builder_status = Some("Set Pos1 and Pos2 first".to_string());
            return;
        };
        let Some(vol) = region_volume(p1, p2) else {
            return;
        };
        if vol > MAX_FILL_CLIPBOARD_BLOCKS {
            self.builder_status = Some(format!(
                "Copy volume {vol} exceeds cap {MAX_FILL_CLIPBOARD_BLOCKS}"
            ));
            return;
        }
        let clip = VoxelClipboard::copy_from(&mut self.stream_world, p1, p2);
        self.builder_status = Some(format!(
            "Copied {:?} ({} blocks)",
            clip.size,
            clip.blocks.len()
        ));
        self.clipboard = Some(clip);
    }
}

fn draw_builder_hotbar(
    egui_ctx: &egui::Context,
    hotbar: &[BlockId; 9],
    active_slot: &mut usize,
    registry: &aetheris_core::MaterialRegistry,
) {
    egui::Area::new(egui::Id::new("builder_hotbar"))
        .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -12.0])
        .show(egui_ctx, |ui| {
            egui::Frame::NONE
                .fill(egui::Color32::from_black_alpha(190))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_gray(90)))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for (i, &id) in hotbar.iter().enumerate() {
                            let mat = registry.get(id);
                            let selected = i == *active_slot;
                            let rgb = mat.base_color;
                            let swatch = egui::Color32::from_rgb(
                                (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
                            );
                            let short_name: String = mat.name.chars().take(9).collect();
                            let border = if selected {
                                egui::Stroke::new(2.0_f32, egui::Color32::GOLD)
                            } else {
                                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70))
                            };
                            let fill = if selected {
                                egui::Color32::from_rgba_unmultiplied(60, 52, 24, 220)
                            } else {
                                egui::Color32::from_rgba_unmultiplied(24, 24, 28, 180)
                            };

                            let resp = egui::Frame::NONE
                                .fill(fill)
                                .stroke(border)
                                .corner_radius(3.0)
                                .inner_margin(egui::Margin::symmetric(6, 4))
                                .show(ui, |ui| {
                                    ui.vertical_centered(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.small(format!("{}", i + 1));
                                            let (rect, _) = ui.allocate_exact_size(
                                                egui::vec2(12.0, 12.0),
                                                egui::Sense::hover(),
                                            );
                                            ui.painter().rect_filled(rect, 2.0, swatch);
                                        });
                                        ui.small(short_name);
                                    });
                                })
                                .response;
                            if resp.interact(egui::Sense::click()).clicked() {
                                *active_slot = i;
                            }
                        }
                    });
                });
        });
}

fn cam_block_coord(cam: &Camera) -> [i64; 3] {
    [
        cam.pos.x.floor() as i64,
        cam.pos.y.floor() as i64,
        cam.pos.z.floor() as i64,
    ]
}

fn region_volume(p1: [i64; 3], p2: [i64; 3]) -> Option<i128> {
    let sx = (p1[0].max(p2[0]) as i128) - (p1[0].min(p2[0]) as i128) + 1;
    let sy = (p1[1].max(p2[1]) as i128) - (p1[1].min(p2[1]) as i128) + 1;
    let sz = (p1[2].max(p2[2]) as i128) - (p1[2].min(p2[2]) as i128) + 1;
    Some(sx.saturating_mul(sy).saturating_mul(sz))
}

fn f3_strip_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(egui::Color32::from_black_alpha(165))
        .inner_margin(egui::Margin::symmetric(7, 4))
}

fn f3_line(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.add(
        egui::Label::new(
            egui::RichText::new(text.into())
                .monospace()
                .size(11.5)
                .color(egui::Color32::from_gray(238)),
        )
        .wrap_mode(egui::TextWrapMode::Truncate),
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_f3_overlay(
    egui_ctx: &egui::Context,
    snap: &TelemetrySnapshot,
    budgets: &MemoryBudgets,
    live_p99_ms: f64,
    world_name: &str,
    mode: ControlMode,
    camera: &Camera,
    sun_el: f32,
    sun_az: f32,
    preset: QualityPreset,
    quality: &QualityConfig,
    edited_bricks: usize,
    target_hit: Option<&RaycastHit>,
    target_mat_name: Option<&str>,
) -> (egui::Rect, egui::Rect) {
    let bx = camera.pos.x.floor() as i64;
    let by = camera.pos.y.floor() as i64;
    let bz = camera.pos.z.floor() as i64;
    let brick = split_block_coord(bx, by, bz);
    let cx = bx.div_euclid(16);
    let cz = bz.div_euclid(16);
    let facing = facing_cardinal(camera.forward());
    let yaw_deg = wrap_degrees_180(camera.yaw.to_degrees());
    let pitch_deg = camera.pitch.to_degrees();

    let viewport = egui_ctx.input(|i| i.viewport_rect());
    let max_panel_w = (viewport.width() * 0.48 - 14.0).max(240.0);
    let inner_max_w = (max_panel_w - 14.0).max(180.0);

    let left_resp = egui::Area::new(egui::Id::new("f3_left"))
        .anchor(egui::Align2::LEFT_TOP, [8.0, 8.0])
        .default_width(max_panel_w)
        .constrain(true)
        .interactable(false)
        .show(egui_ctx, |ui| {
            f3_strip_frame().show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                f3_line(
                    ui,
                    concat!(
                        "Aetheris ",
                        env!("CARGO_PKG_VERSION"),
                        " (Rust + Vulkan 1.3)"
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "FPS: {:.1} | CPU {:.2} ms (p99 {:.2} ms) | GPU {:.2} ms",
                        snap.fps, snap.frame_time_ms, live_p99_ms, snap.gpu_frame_ms
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "World: {} | Mode: {} | Speed: {:.1} m/s",
                        world_name,
                        mode.label(),
                        camera.move_speed
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "XYZ: {:.3} / {:.3} / {:.3}",
                        camera.pos.x, camera.pos.y, camera.pos.z
                    ),
                );
                f3_line(
                    ui,
                    format!("Block: {bx} {by} {bz} | Chunk(16): [{cx}, {cz}]"),
                );
                f3_line(
                    ui,
                    match brick {
                        Some((bc, [lx, ly, lz])) => format!(
                            "Brick(32³): [{}, {}, {}] (local {lx} {ly} {lz})",
                            bc.0.x, bc.0.y, bc.0.z
                        ),
                        None => "Outside the brick grid".into(),
                    },
                );
                f3_line(
                    ui,
                    format!("Facing: {facing} ({yaw_deg:.1}° / {pitch_deg:.1}°)"),
                );
                f3_line(ui, format!("Sun: elev {sun_el:.1}° azim {sun_az:.1}°"));
                f3_line(
                    ui,
                    format!(
                        "LOD Nodes: {} | Tris: {}",
                        snap.lod_nodes_resident, snap.triangles
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "Culling: {}/{} visible ({} culled)",
                        snap.gpu_meshes_visible, snap.gpu_meshes_total, snap.gpu_meshes_culled
                    ),
                );
            });
        });

    let right_resp = egui::Area::new(egui::Id::new("f3_right"))
        .anchor(egui::Align2::RIGHT_TOP, [-8.0, 8.0])
        .default_width(max_panel_w)
        .layout(egui::Layout::top_down(egui::Align::RIGHT))
        .constrain(true)
        .interactable(false)
        .show(egui_ctx, |ui| {
            f3_strip_frame().show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                f3_line(
                    ui,
                    format!(
                        "GPU: {} ({}x{} @ {})",
                        snap.gpu_name,
                        snap.resolution[0],
                        snap.resolution[1],
                        preset.label()
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "Features: CSM | GTAO:{} | GI:{} | Clouds:{} | Fog:{} | TAA:{} | Bloom:{}",
                        on_off(quality.enable_gtao),
                        on_off(quality.enable_voxel_gi),
                        quality.cloud_steps,
                        on_off(quality.enable_froxel_fog),
                        on_off(quality.enable_taa),
                        on_off(quality.enable_bloom),
                    ),
                );
                f3_line(
                    ui,
                    format!(
                        "RAM RSS: {:.1} / {:.0} MiB (Brick Cache: {:.1} MiB | Edits: {} bricks)",
                        snap.rss_mib,
                        budgets.ram_budget_mib,
                        snap.brick_cache_ram_mib,
                        edited_bricks
                    ),
                );
                let vram_budget = if snap.vram_driver_budget_mib > 0.0 {
                    snap.vram_driver_budget_mib
                } else {
                    budgets.vram_budget_mib
                };
                f3_line(
                    ui,
                    format!(
                        "VRAM: {:.1} MiB alloc (Arena {:.1} MiB) | Driver {:.1} / {:.0} MiB",
                        snap.vram_allocated_mib,
                        snap.vram_mega_buffer_mib,
                        snap.vram_driver_usage_mib,
                        vram_budget
                    ),
                );
                if let (Some(hit), Some(name)) = (target_hit, target_mat_name) {
                    f3_line(
                        ui,
                        format!(
                            "Targeted Block: ({}, {}, {}) [{}] {} (face {},{},{} | {:.1}m)",
                            hit.block[0],
                            hit.block[1],
                            hit.block[2],
                            hit.block_id.0,
                            name,
                            hit.face_normal[0],
                            hit.face_normal[1],
                            hit.face_normal[2],
                            hit.distance
                        ),
                    );
                } else {
                    f3_line(ui, "Targeted Block: None");
                }
            });
        });

    (left_resp.response.rect, right_resp.response.rect)
}

fn draw_crosshair(egui_ctx: &egui::Context, has_target: bool) {
    let center = egui_ctx.input(|i| i.viewport_rect()).center();
    let painter = egui_ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("center_crosshair"),
    ));
    let arm = 8.0_f32;
    let shadow = egui::Stroke::new(3.0_f32, egui::Color32::from_black_alpha(180));
    let fg_color = if has_target {
        egui::Color32::from_rgb(150, 245, 255)
    } else {
        egui::Color32::WHITE
    };
    let fg = egui::Stroke::new(1.5_f32, fg_color);

    let h0 = egui::pos2(center.x - arm, center.y);
    let h1 = egui::pos2(center.x + arm, center.y);
    let v0 = egui::pos2(center.x, center.y - arm);
    let v1 = egui::pos2(center.x, center.y + arm);

    painter.line_segment([h0, h1], shadow);
    painter.line_segment([v0, v1], shadow);
    painter.line_segment([h0, h1], fg);
    painter.line_segment([v0, v1], fg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_flat_sandbox_world;

    #[test]
    fn compute_world_orbit_pose_scales_generically_from_bounds() {
        let small = AethManifest {
            name: "Small".to_string(),
            bounds_min: [-10, 0, -10],
            bounds_max: [10, 20, 10],
            total_blocks: 100,
            max_lod: 5,
            spawn_pos: [0.0, 2.0, 0.0],
            lod_counts: [1, 0, 0, 0, 0, 0],
        };
        let (eye_s, tgt_s) = compute_world_orbit_pose(&small, 0.0);
        assert_eq!(tgt_s, DVec3::new(0.0, 10.0, 0.0));
        // 20 * 1.45 = 29 -> clamped to min radius 65.0
        assert!((eye_s.x - 65.0).abs() < 1e-6);
        assert!((eye_s.y - 12.4).abs() < 1e-6);

        let mega = AethManifest {
            name: "Mega".to_string(),
            bounds_min: [-1952, -2048, -1952],
            bounds_max: [1951, 1951, 2047],
            total_blocks: 1_073_503_761,
            max_lod: 5,
            spawn_pos: [0.0, -559.0, 60.0],
            lod_counts: [1, 0, 0, 0, 0, 0],
        };
        let (eye_m, tgt_m) = compute_world_orbit_pose(&mega, 0.0);
        // 3999 * 1.45 = 5798.55 -> clamped to max radius 4200.0
        assert!(((eye_m.x - tgt_m.x) - 4200.0).abs() < 1e-6);
        assert!((eye_m.y - (tgt_m.y + 3999.0 * 0.12)).abs() < 1e-6);
    }

    #[test]
    fn flat_sandbox_world_builds_and_generates_spawn_bookmark() {
        let flat = generate_flat_sandbox_world();
        assert_eq!(flat.manifest().name, "Flat_Sandbox_256x256");
        assert!(flat.manifest().total_blocks > 65_536);
        let bm = build_world_spawn_bookmark("flat", &flat);
        assert_eq!(bm.tag, "Spawn");
        assert_eq!(bm.control_mode(), ControlMode::Builder);
    }

    #[test]
    fn global_world_discovery_finds_xdg_and_selects_first_archive() {
        let tmp = std::env::temp_dir().join(format!("aetheris_world_disc_{}", std::process::id()));
        let alpha_dir = tmp.join("alpha.aeth");
        let citadel_dir = tmp.join("citadel.aeth");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::create_dir_all(&citadel_dir).unwrap();
        fs::write(alpha_dir.join("manifest.json"), "{}").unwrap();
        fs::write(citadel_dir.join("manifest.json"), "{}").unwrap();

        unsafe {
            std::env::set_var("AETHERIS_WORLDS_DIR", &tmp);
        }
        let dirs = discover_world_dirs();
        assert!(dirs.iter().any(|d| d == &tmp));

        let listed = scan_available_worlds();
        assert!(listed.iter().any(|w| w.ends_with("alpha.aeth")));
        assert!(listed.iter().any(|w| w.ends_with("citadel.aeth")));

        let def = find_default_world();
        assert!(
            def.ends_with("alpha.aeth"),
            "expected first sorted archive alpha.aeth, got {def}"
        );

        unsafe {
            std::env::remove_var("AETHERIS_WORLDS_DIR");
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn freecam_velocity_exponential_smoothing_converges_and_clamps_dt() {
        assert!((clamp_frame_dt(0.5) - 0.05).abs() < 1e-6);
        assert!((clamp_frame_dt(0.0001) - 0.0005).abs() < 1e-6);
        assert!((clamp_frame_dt(f32::NAN) - 0.0005).abs() < 1e-6);

        let target = DVec3::new(24.0, 0.0, 0.0);
        let mut vel = DVec3::ZERO;
        let mut prev_x = -1.0;
        for _ in 0..20 {
            vel = step_freecam_velocity(vel, target, 0.0167);
            assert!(vel.x > prev_x && vel.x <= target.x);
            prev_x = vel.x;
        }
        assert!(vel.x > 22.0, "expected smooth convergence, got {}", vel.x);

        for _ in 0..80 {
            vel = step_freecam_velocity(vel, DVec3::ZERO, 0.0167);
        }
        assert_eq!(vel, DVec3::ZERO);
    }

    #[test]
    fn mouse_delta_clamping_and_post_lock_discard() {
        let mut ignore_next = true;
        assert_eq!(filter_mouse_delta(840.0, -410.0, &mut ignore_next), None);
        assert!(!ignore_next);

        assert_eq!(
            filter_mouse_delta(2500.0, -1900.0, &mut ignore_next),
            Some(DVec2::new(500.0, -500.0))
        );
        assert_eq!(filter_mouse_delta(f64::NAN, 1.0, &mut ignore_next), None);
        assert_eq!(
            filter_mouse_delta(1.0, f64::INFINITY, &mut ignore_next),
            None
        );

        let mut cam = Camera::default();
        apply_camera_look_delta(&mut cam, 25.0 * std::f32::consts::TAU + 0.5, 4.0);
        assert!(cam.yaw >= -std::f32::consts::PI && cam.yaw <= std::f32::consts::PI);
        assert!((cam.pitch - 1.55).abs() < 1e-6);
        let yaw_before = cam.yaw;
        apply_camera_look_delta(&mut cam, f32::NAN, 0.2);
        assert_eq!(cam.yaw, yaw_before);
    }

    #[test]
    fn f3_overlay_stays_within_1280x720_and_never_overlaps() {
        let egui_ctx = egui::Context::default();
        let budgets = MemoryBudgets::default();
        let snap = TelemetrySnapshot {
            gpu_name: "Generic Discrete Vulkan 1.3 GPU with Long Driver Version String 570.124.04"
                .to_string(),
            resolution: [1280, 720],
            fps: 120.5,
            frame_time_ms: 8.3,
            gpu_frame_ms: 5.1,
            lod_nodes_resident: 6400,
            gpu_meshes_visible: 1420,
            gpu_meshes_total: 4200,
            gpu_meshes_culled: 2780,
            triangles: 12_345_678,
            ..Default::default()
        };
        let cam = Camera::default();
        let quality = QualityPreset::High.config();
        let hit = RaycastHit {
            block: [-1234, -560, 7890],
            place: [-1234, -559, 7890],
            face_normal: [0, 1, 0],
            distance: 14.7,
            block_id: BlockId::CASTLE_BRICK,
        };

        let mut left_rect = egui::Rect::NOTHING;
        let mut right_rect = egui::Rect::NOTHING;
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 720.0),
                )),
                ..Default::default()
            };
            let _ = egui_ctx.run(raw_input, |ctx| {
                (left_rect, right_rect) = draw_f3_overlay(
                    ctx,
                    &snap,
                    &budgets,
                    11.2,
                    "Floating_Citadel_Megastructure_Long_Archive_Name_Test",
                    ControlMode::Freecam,
                    &cam,
                    38.5,
                    142.0,
                    QualityPreset::High,
                    &quality,
                    12,
                    Some(&hit),
                    Some("carved_marble_pillar_extra_long_material_name"),
                );
            });
        }

        assert!(left_rect.min.x >= 0.0 && left_rect.min.y >= 0.0);
        assert!(left_rect.max.x <= 1280.0 && left_rect.max.y <= 720.0);
        assert!(right_rect.min.x >= 0.0 && right_rect.min.y >= 0.0);
        assert!(right_rect.max.x <= 1280.0 && right_rect.max.y <= 720.0);
        assert!(
            left_rect.max.x < right_rect.min.x,
            "expected no overlap: left={left_rect:?}, right={right_rect:?}"
        );
    }

    #[test]
    fn window_icon_decodes_to_valid_rgba() {
        assert!(load_window_icon().is_some());
    }
}
