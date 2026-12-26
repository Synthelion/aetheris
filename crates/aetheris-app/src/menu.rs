//! Engine Main Menu, Pause Overlay, World Switcher & `.mca` Importer,
//! Waypoints & Coordinate Teleport (`bookmarks.json`), Graphics & Atmosphere, and Controls.

use crate::player::ControlMode;
use aetheris_core::{QualityConfig, QualityPreset};
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Active menu page within either the Title Screen or Pause Menu.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum MenuPage {
    #[default]
    Home,
    Worlds,
    Waypoints,
    Graphics,
    Controls,
}

fn default_bookmark_mode() -> String {
    "Freecam".to_string()
}

/// Serializable waypoint / teleport destination stored in `<world_dir>/bookmarks.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldBookmark {
    pub name: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub tag: String,
    pub pos: [f64; 3],
    pub target: [f64; 3],
    #[serde(default = "default_bookmark_mode")]
    pub default_mode: String,
}

impl WorldBookmark {
    /// Parse `default_mode` into the corresponding `ControlMode`.
    pub fn control_mode(&self) -> ControlMode {
        parse_control_mode(&self.default_mode)
    }
}

/// Parse a textual control mode label (`"Explorer"`, `"Builder"`, `"Freecam"`).
pub fn parse_control_mode(label: &str) -> ControlMode {
    match label.trim().to_ascii_lowercase().as_str() {
        "explorer" | "walk" => ControlMode::Explorer,
        "builder" | "build" => ControlMode::Builder,
        _ => ControlMode::Freecam,
    }
}

/// Load dynamic world bookmarks from `<world_dir>/bookmarks.json` if present.
pub fn load_world_bookmarks(world_dir: &Path) -> Result<Vec<WorldBookmark>, String> {
    let path = world_dir.join("bookmarks.json");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text =
        fs::read_to_string(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    serde_json::from_str::<Vec<WorldBookmark>>(&text)
        .map_err(|e| format!("invalid {}: {e}", path.display()))
}

/// Persist world bookmarks back to `<world_dir>/bookmarks.json`.
pub fn save_world_bookmarks(world_dir: &Path, bookmarks: &[WorldBookmark]) -> Result<(), String> {
    fs::create_dir_all(world_dir)
        .map_err(|e| format!("failed to create {}: {e}", world_dir.display()))?;
    let path = world_dir.join("bookmarks.json");
    let json = serde_json::to_string_pretty(bookmarks)
        .map_err(|e| format!("failed to serialize bookmarks: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

/// Parse `X`, `Y`, `Z` coordinate strings for manual teleportation.
pub fn parse_teleport_coords(x: &str, y: &str, z: &str) -> Result<[f64; 3], String> {
    let px = x
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("Invalid X coordinate: '{}'", x.trim()))?;
    let py = y
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("Invalid Y coordinate: '{}'", y.trim()))?;
    let pz = z
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("Invalid Z coordinate: '{}'", z.trim()))?;
    if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
        return Err("Coordinates must be finite numbers".to_string());
    }
    Ok([px, py, pz])
}

/// Action returned from the menu UI to `InteractiveApp`.
#[derive(Clone, Debug, PartialEq)]
pub enum MenuAction {
    None,
    Resume,
    ReturnToTitle,
    LoadWorld(String),
    CreateFlatWorld,
    ImportMca {
        save_dir: String,
        out_dir: String,
    },
    Teleport {
        pos: [f64; 3],
        target: [f64; 3],
        mode: ControlMode,
    },
    AddCurrentWaypoint {
        name: String,
        subtitle: String,
        tag: String,
    },
    SaveEdits,
    Quit,
}

/// Persistent UI state for the Title Screen & Pause Menu.
#[derive(Clone, Debug)]
pub struct MenuState {
    pub page: MenuPage,
    pub enable_sky_zones: bool,
    pub waypoint_filter: String,
    pub teleport_x: String,
    pub teleport_y: String,
    pub teleport_z: String,
    pub new_waypoint_name: String,
    pub new_waypoint_subtitle: String,
    pub custom_world_path: String,
    pub import_mca_save_dir: String,
    pub import_mca_out_dir: String,
    pub resource_pack_input: String,
    pub apply_resource_pack: bool,
    pub clear_resource_pack: bool,
    pub local_status: Option<String>,
}

impl Default for MenuState {
    fn default() -> Self {
        Self {
            page: MenuPage::Home,
            enable_sky_zones: true,
            waypoint_filter: String::new(),
            teleport_x: "0".to_string(),
            teleport_y: "64".to_string(),
            teleport_z: "0".to_string(),
            new_waypoint_name: String::new(),
            new_waypoint_subtitle: String::new(),
            custom_world_path: String::new(),
            import_mca_save_dir: String::new(),
            import_mca_out_dir: "worlds/imported.aeth".to_string(),
            resource_pack_input: String::new(),
            apply_resource_pack: false,
            clear_resource_pack: false,
            local_status: None,
        }
    }
}

/// Live engine and world state borrowed for rendering one menu frame.
pub struct MenuContext<'a> {
    pub is_title_screen: bool,
    pub is_pause: bool,
    pub gpu_name: &'a str,
    pub fps_smooth: f64,
    pub world_name: &'a str,
    pub world_spec: &'a str,
    pub world_total_blocks: u64,
    pub world_bounds_min: [i64; 3],
    pub world_bounds_max: [i64; 3],
    pub world_lod0_bricks: usize,
    pub world_has_source_dir: bool,
    pub world_spawn_bookmark: &'a WorldBookmark,
    pub world_bookmarks: &'a [WorldBookmark],
    pub edited_bricks: usize,
    pub available_worlds: &'a [String],
    pub has_resource_pack: bool,
    pub import_in_progress: bool,
    pub current_waypoint_pos: [f64; 3],
    pub control_mode: &'a mut ControlMode,
    pub preset: &'a mut QualityPreset,
    pub quality: &'a mut QualityConfig,
    pub clouds_on: &'a mut bool,
    pub cloud_band_y: &'a mut [f32; 3],
    pub bloom_strength: &'a mut f32,
    pub fov_y_deg: &'a mut f32,
    pub manual_exposure: &'a mut f32,
    pub sun_elev_deg: &'a mut f32,
    pub sun_azim_deg: &'a mut f32,
    pub cycle_sun: &'a mut bool,
    pub sun_cycle_speed: &'a mut f32,
    pub sse_threshold: &'a mut f32,
    pub enable_hiz: &'a mut bool,
    pub fly_speed: &'a mut f32,
    pub status_message: Option<&'a str>,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ButtonStyle {
    Default,
    Primary,
    Active,
}

/// Draw the Title Screen or Pause Overlay and return any requested `MenuAction`.
pub fn draw_menu(
    egui_ctx: &egui::Context,
    state: &mut MenuState,
    ctx: &mut MenuContext<'_>,
) -> MenuAction {
    let viewport = egui_ctx.input(|i| i.viewport_rect());
    paint_menu_backdrop(
        egui_ctx,
        viewport,
        ctx.is_title_screen,
        ctx.is_pause,
        state.page,
    );

    if state.page == MenuPage::Home {
        if ctx.is_pause {
            return draw_pause_home(egui_ctx, state, ctx);
        }
        return draw_title_home(egui_ctx, viewport, state, ctx);
    }

    draw_subpage_shell(egui_ctx, viewport, state, ctx)
}

/// Shared quality, atmosphere, time-of-day, cloud, camera, and speed controls
/// used by both `MenuPage::Graphics` and the `[F5]` Quick Tweaks overlay.
#[allow(clippy::too_many_arguments)]
pub fn draw_quality_controls(
    ui: &mut egui::Ui,
    preset: &mut QualityPreset,
    quality: &mut QualityConfig,
    clouds_on: &mut bool,
    cloud_band_y: &mut [f32; 3],
    bloom_strength: &mut f32,
    fov_y_deg: &mut f32,
    enable_sky_zones: &mut bool,
    manual_exp: &mut f32,
    sun_el: &mut f32,
    sun_az: &mut f32,
    cycle_sun: &mut bool,
    sun_cycle_speed: &mut f32,
    sse: &mut f32,
    hiz: &mut bool,
    speed: &mut f32,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Preset:")
                .strong()
                .color(Color32::from_rgb(215, 226, 240)),
        );
        for p in QualityPreset::ALL {
            if ui.selectable_label(*preset == p, p.label()).clicked() {
                *preset = p;
                *quality = p.config();
                *clouds_on = quality.cloud_steps > 0;
            }
        }
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Time:")
                .strong()
                .color(Color32::from_rgb(215, 226, 240)),
        );
        for (label, el, az) in [
            ("Dawn", 5.0_f32, 80.0_f32),
            ("Noon", 58.0, 155.0),
            ("Golden", 14.0, 245.0),
            ("Dusk", 2.0, 268.0),
            ("Night", -14.0, 290.0),
        ] {
            if ui.small_button(label).clicked() {
                *sun_el = el;
                *sun_az = az;
                *cycle_sun = false;
            }
        }
    });

    ui.add_space(4.0);
    ui.checkbox(
        enable_sky_zones,
        RichText::new("Custom Sky Zones (World-Defined Atmospheric Regions)")
            .color(Color32::from_rgb(132, 232, 255)),
    );

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(clouds_on, "Volumetric Clouds");
        ui.checkbox(&mut quality.enable_froxel_fog, "Froxel Fog");
        ui.checkbox(&mut quality.enable_gtao, "GTAO");
        ui.checkbox(&mut quality.enable_voxel_gi, "Voxel GI");
        ui.checkbox(&mut quality.enable_taa, "TAA");
        ui.checkbox(&mut quality.enable_bloom, "Bloom");
        ui.checkbox(&mut quality.enable_auto_exposure, "Auto-EV");
        ui.checkbox(cycle_sun, "Day/Night");
        ui.checkbox(hiz, "Hi-Z Culling");
    });

    ui.add_space(4.0);
    if !quality.enable_auto_exposure {
        ui.add(egui::Slider::new(manual_exp, 0.2..=4.0).text("Manual Exposure"));
    }
    if quality.enable_bloom {
        ui.add(egui::Slider::new(bloom_strength, 0.0..=0.20).text("Bloom Strength"));
    }
    ui.add(egui::Slider::new(sun_el, -25.0..=85.0).text("Sun Elevation °"));
    ui.add(egui::Slider::new(sun_az, 0.0..=360.0).text("Sun Azimuth °"));
    if *cycle_sun {
        ui.add(
            egui::Slider::new(sun_cycle_speed, 0.02_f32..=3.0_f32)
                .logarithmic(true)
                .suffix("x")
                .text("Day/Night Speed"),
        );
    }
    if *clouds_on {
        ui.add(egui::Slider::new(&mut cloud_band_y[0], -400.0..=1200.0).text("Cloud Base Y"));
        let min_top = cloud_band_y[0] + 80.0;
        if cloud_band_y[1] < min_top {
            cloud_band_y[1] = min_top;
        }
        ui.add(egui::Slider::new(&mut cloud_band_y[1], min_top..=1800.0).text("Cloud Top Y"));
        cloud_band_y[2] = cloud_band_y[2].max(cloud_band_y[1] + 350.0);
    }
    ui.add(egui::Slider::new(fov_y_deg, 45.0..=110.0).text("Camera FOV °"));
    ui.add(egui::Slider::new(sse, 0.8..=6.0).text("LOD SSE (px)"));
    ui.add(
        egui::Slider::new(speed, 0.5..=1000.0)
            .logarithmic(true)
            .text("Fly Speed (m/s)"),
    );
}

fn paint_menu_backdrop(
    egui_ctx: &egui::Context,
    viewport: Rect,
    is_title_screen: bool,
    is_pause: bool,
    page: MenuPage,
) {
    let painter = egui_ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("aetheris_menu_backdrop"),
    ));

    if is_pause {
        painter.rect_filled(viewport, 0.0, Color32::from_black_alpha(128));
        return;
    }

    if is_title_screen && page == MenuPage::Home {
        // Subtle left-edge gradient behind the sidebar dock, keeping the 3D viewport unobstructed.
        let grad_w = (viewport.width() * 0.42).clamp(320.0, 560.0);
        let mut mesh = egui::Mesh::default();
        for (x, alpha) in [(viewport.left(), 145), (viewport.left() + grad_w, 0)] {
            for y in [viewport.top(), viewport.bottom()] {
                mesh.colored_vertex(Pos2::new(x, y), Color32::from_black_alpha(alpha));
            }
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(2, 1, 3);
        painter.add(mesh);
    } else {
        painter.rect_filled(viewport, 0.0, Color32::from_black_alpha(86));
    }
}

fn draw_title_home(
    egui_ctx: &egui::Context,
    viewport: Rect,
    state: &mut MenuState,
    ctx: &MenuContext<'_>,
) -> MenuAction {
    let mut action = MenuAction::None;
    let dock_w = 316.0_f32.min((viewport.width() - 32.0).max(260.0));
    let margin_x = (viewport.width() * 0.035).clamp(18.0, 48.0);

    egui::Area::new(egui::Id::new("aetheris_title_sidebar"))
        .anchor(egui::Align2::LEFT_CENTER, [margin_x, 0.0])
        .show(egui_ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 16, 23, 218))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(74, 152, 186, 130),
                ))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.set_width(dock_w);
                    ui.label(
                        RichText::new("A E T H E R I S")
                            .size(28.0)
                            .strong()
                            .color(Color32::from_rgb(242, 247, 252)),
                    );
                    ui.label(
                        RichText::new("64-BIT VOXEL ENGINE  •  VULKAN 1.3")
                            .size(10.5)
                            .strong()
                            .color(Color32::from_rgb(96, 208, 238)),
                    );
                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(12.0);

                    let btn_w = dock_w;
                    let btn_h = 36.0;
                    let gap = 7.0;

                    if ui_button(ui, "Enter World", btn_w, btn_h, ButtonStyle::Primary).clicked() {
                        action = MenuAction::Resume;
                    }
                    ui.add_space(gap);

                    if ui_button(ui, "Worlds & Importer", btn_w, btn_h, ButtonStyle::Default)
                        .clicked()
                    {
                        state.page = MenuPage::Worlds;
                    }
                    ui.add_space(gap);

                    if ui_button(
                        ui,
                        "Waypoints & Teleport",
                        btn_w,
                        btn_h,
                        ButtonStyle::Default,
                    )
                    .clicked()
                    {
                        state.page = MenuPage::Waypoints;
                    }
                    ui.add_space(gap);

                    if ui_button(
                        ui,
                        "Graphics & Atmosphere",
                        btn_w,
                        btn_h,
                        ButtonStyle::Default,
                    )
                    .clicked()
                    {
                        state.page = MenuPage::Graphics;
                    }
                    ui.add_space(gap);

                    if ui_button(ui, "Controls & Help", btn_w, btn_h, ButtonStyle::Default)
                        .clicked()
                    {
                        state.page = MenuPage::Controls;
                    }
                    ui.add_space(gap);

                    if ui_button(ui, "Quit", btn_w, btn_h, ButtonStyle::Default).clicked() {
                        action = MenuAction::Quit;
                    }

                    if let Some(msg) = ctx.status_message {
                        ui.add_space(10.0);
                        draw_status_pill(ui, msg);
                    }

                    ui.add_space(14.0);
                    ui.separator();
                    ui.add_space(8.0);
                    let blocks = format_block_count(ctx.world_total_blocks);
                    ui.label(
                        RichText::new(format!("{} ({blocks} blocks)", ctx.world_name))
                            .size(11.5)
                            .strong()
                            .color(Color32::from_rgb(212, 228, 242)),
                    );
                    ui.label(
                        RichText::new(format!(
                            "v{} • {} • {:.0} FPS",
                            env!("CARGO_PKG_VERSION"),
                            ctx.gpu_name,
                            ctx.fps_smooth
                        ))
                        .size(10.5)
                        .color(Color32::from_gray(165)),
                    );
                });
        });

    action
}

fn draw_pause_home(
    egui_ctx: &egui::Context,
    state: &mut MenuState,
    ctx: &mut MenuContext<'_>,
) -> MenuAction {
    let mut action = MenuAction::None;

    egui::Area::new(egui::Id::new("aetheris_pause_menu"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(egui_ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(14, 18, 25, 228))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(66, 110, 138)))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.set_width(344.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("PAUSED")
                                .size(21.0)
                                .strong()
                                .color(Color32::from_rgb(240, 246, 252)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{}  •  {}  •  {:.0} FPS",
                                ctx.world_name,
                                ctx.control_mode.label(),
                                ctx.fps_smooth
                            ))
                            .size(12.0)
                            .color(Color32::from_rgb(138, 214, 240)),
                        );

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            let w = (340.0 - 12.0) / 3.0;
                            for (mode, key) in [
                                (ControlMode::Freecam, "F1"),
                                (ControlMode::Explorer, "F2"),
                                (ControlMode::Builder, "F4"),
                            ] {
                                let style = if *ctx.control_mode == mode {
                                    ButtonStyle::Active
                                } else {
                                    ButtonStyle::Default
                                };
                                if ui_button(
                                    ui,
                                    &format!("{} [{key}]", mode.label()),
                                    w,
                                    28.0,
                                    style,
                                )
                                .clicked()
                                {
                                    *ctx.control_mode = mode;
                                }
                            }
                        });

                        ui.add_space(12.0);
                        let btn_w = 340.0;
                        let btn_h = 35.0;
                        let gap = 7.0;

                        if ui_button(ui, "Resume [Esc]", btn_w, btn_h, ButtonStyle::Primary)
                            .clicked()
                        {
                            action = MenuAction::Resume;
                        }
                        ui.add_space(gap);

                        if ui_button(
                            ui,
                            "Waypoints & Teleport",
                            btn_w,
                            btn_h,
                            ButtonStyle::Default,
                        )
                        .clicked()
                        {
                            state.page = MenuPage::Waypoints;
                        }
                        ui.add_space(gap);

                        if ui_button(
                            ui,
                            "Graphics & Atmosphere",
                            btn_w,
                            btn_h,
                            ButtonStyle::Default,
                        )
                        .clicked()
                        {
                            state.page = MenuPage::Graphics;
                        }
                        ui.add_space(gap);

                        ui.horizontal(|ui| {
                            let half = (btn_w - 8.0) * 0.5;
                            if ui_button(ui, "Worlds", half, btn_h, ButtonStyle::Default).clicked()
                            {
                                state.page = MenuPage::Worlds;
                            }
                            ui.add_space(2.0);
                            if ui_button(ui, "Controls", half, btn_h, ButtonStyle::Default)
                                .clicked()
                            {
                                state.page = MenuPage::Controls;
                            }
                        });
                        ui.add_space(gap);

                        let save_label = if ctx.edited_bricks > 0 {
                            format!("Save Edits (.aethdelta) [{}]", ctx.edited_bricks)
                        } else {
                            "Save Edits (.aethdelta)".to_string()
                        };
                        if ui_button(ui, &save_label, btn_w, btn_h, ButtonStyle::Default).clicked()
                        {
                            action = MenuAction::SaveEdits;
                        }
                        ui.add_space(gap);

                        if ui_button(ui, "Main Menu", btn_w, btn_h, ButtonStyle::Default).clicked()
                        {
                            action = MenuAction::ReturnToTitle;
                        }
                        ui.add_space(gap);

                        if ui_button(ui, "Quit", btn_w, btn_h, ButtonStyle::Default).clicked() {
                            action = MenuAction::Quit;
                        }

                        if let Some(msg) = ctx.status_message {
                            ui.add_space(10.0);
                            draw_status_pill(ui, msg);
                        }
                    });
                });
        });

    action
}

fn draw_subpage_shell(
    egui_ctx: &egui::Context,
    viewport: Rect,
    state: &mut MenuState,
    ctx: &mut MenuContext<'_>,
) -> MenuAction {
    let mut action = MenuAction::None;

    let target_w = match state.page {
        MenuPage::Worlds | MenuPage::Waypoints => 800.0_f32,
        MenuPage::Graphics | MenuPage::Controls => 700.0_f32,
        MenuPage::Home => 560.0_f32,
    };
    let panel_w = target_w.min((viewport.width() - 32.0).max(360.0));
    let max_panel_h = (viewport.height() - 48.0).max(320.0);

    let title = match state.page {
        MenuPage::Worlds => "Worlds & Importer",
        MenuPage::Waypoints => "Waypoints & Teleport",
        MenuPage::Graphics => "Graphics & Atmosphere",
        MenuPage::Controls => "Controls & Help",
        MenuPage::Home => "Menu",
    };

    egui::Area::new(egui::Id::new("aetheris_menu_subpage"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(egui_ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(14, 18, 25, 234))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(66, 108, 136)))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(16))
                .show(ui, |ui| {
                    ui.set_width(panel_w);
                    ui.set_max_height(max_panel_h);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(title)
                                .size(20.0)
                                .strong()
                                .color(Color32::from_rgb(242, 247, 252)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            if ui_button(ui, "Back [Esc]", 104.0, 28.0, ButtonStyle::Default)
                                .clicked()
                            {
                                state.page = MenuPage::Home;
                            }
                            if ctx.is_pause
                                && ui_button(ui, "Resume", 86.0, 28.0, ButtonStyle::Primary)
                                    .clicked()
                            {
                                action = MenuAction::Resume;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(6.0);

                    let scroll_max_h = (max_panel_h - 118.0).max(160.0);
                    egui::ScrollArea::vertical()
                        .max_height(scroll_max_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| match state.page {
                            MenuPage::Worlds => {
                                if let Some(act) = draw_worlds_page(ui, state, ctx) {
                                    action = act;
                                }
                            }
                            MenuPage::Waypoints => {
                                if let Some(act) = draw_waypoints_page(ui, state, ctx) {
                                    action = act;
                                }
                            }
                            MenuPage::Graphics => {
                                draw_graphics_page(ui, state, ctx);
                            }
                            MenuPage::Controls => {
                                draw_controls_page(ui, ctx);
                            }
                            MenuPage::Home => {}
                        });

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if let Some(msg) = state.local_status.as_deref().or(ctx.status_message) {
                            ui.label(
                                RichText::new(msg)
                                    .size(12.5)
                                    .color(Color32::from_rgb(138, 224, 255)),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            if ui_button(ui, "Done", 120.0, 30.0, ButtonStyle::Default).clicked() {
                                state.page = MenuPage::Home;
                            }
                        });
                    });
                });
        });

    action
}

fn draw_worlds_page(
    ui: &mut egui::Ui,
    state: &mut MenuState,
    ctx: &MenuContext<'_>,
) -> Option<MenuAction> {
    let mut out = None;

    // Active world summary + Create Flat Sandbox World quick action
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 34, 46, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(66, 152, 190)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(format!("Active World: {}", ctx.world_name))
                            .strong()
                            .size(15.0)
                            .color(Color32::from_rgb(144, 232, 255)),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Blocks: {}  |  LOD0 Bricks: {}  |  Bounds X[{}..{}] Y[{}..{}] Z[{}..{}]",
                            format_block_count(ctx.world_total_blocks),
                            ctx.world_lod0_bricks,
                            ctx.world_bounds_min[0],
                            ctx.world_bounds_max[0],
                            ctx.world_bounds_min[1],
                            ctx.world_bounds_max[1],
                            ctx.world_bounds_min[2],
                            ctx.world_bounds_max[2],
                        ))
                        .size(11.5)
                        .color(Color32::from_gray(205)),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui_button(ui, "Enter World", 114.0, 30.0, ButtonStyle::Primary).clicked() {
                        out = Some(MenuAction::Resume);
                    }
                });
            });
        });

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Discovered Worlds & Schematics")
                .strong()
                .color(Color32::from_rgb(228, 235, 245)),
        );
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if ui_button(
                ui,
                "Create Flat Sandbox World",
                214.0,
                28.0,
                ButtonStyle::Primary,
            )
            .clicked()
            {
                out = Some(MenuAction::CreateFlatWorld);
            }
        });
    });
    ui.add_space(4.0);

    for world_path in ctx.available_worlds {
        let is_active = ctx.world_spec == world_path;
        let (title, badge, desc) = describe_world_entry(world_path);

        egui::Frame::NONE
            .fill(if is_active {
                Color32::from_rgba_unmultiplied(32, 46, 58, 220)
            } else {
                Color32::from_rgba_unmultiplied(24, 27, 35, 210)
            })
            .stroke(Stroke::new(
                1.0_f32,
                if is_active {
                    Color32::from_rgb(82, 206, 238)
                } else {
                    Color32::from_rgb(56, 62, 74)
                },
            ))
            .corner_radius(CornerRadius::same(3))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&title)
                                    .strong()
                                    .size(14.0)
                                    .color(Color32::from_rgb(242, 246, 252)),
                            );
                            ui.label(
                                RichText::new(format!("[{badge}]"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(112, 214, 245)),
                            );
                            if is_active {
                                ui.label(
                                    RichText::new("● ACTIVE")
                                        .size(11.0)
                                        .strong()
                                        .color(Color32::from_rgb(116, 242, 160)),
                                );
                            }
                        });
                        ui.label(
                            RichText::new(format!("{desc}  -  {world_path}"))
                                .size(11.5)
                                .color(Color32::from_gray(180)),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn_label = if is_active { "Play" } else { "Load & Play" };
                        let btn_style = if is_active {
                            ButtonStyle::Primary
                        } else {
                            ButtonStyle::Default
                        };
                        if ui_button(ui, btn_label, 108.0, 28.0, btn_style).clicked() {
                            out = Some(if is_active {
                                MenuAction::Resume
                            } else {
                                MenuAction::LoadWorld(world_path.clone())
                            });
                        }
                    });
                });
            });
        ui.add_space(5.0);
    }

    ui.add_space(8.0);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 28, 36, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Load Custom World Path (.aeth dir, .litematic, .schem, \"showcase\", or \"flat\")")
                    .strong()
                    .size(13.0)
                    .color(Color32::from_rgb(220, 228, 238)),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let edit_w = (ui.available_width() - 122.0).max(180.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.custom_world_path)
                        .desired_width(edit_w)
                        .hint_text("path/to/world.aeth or structure.litematic"),
                );
                if ui_button(ui, "Load World", 112.0, 28.0, ButtonStyle::Primary).clicked() {
                    let trimmed = state.custom_world_path.trim().to_string();
                    if !trimmed.is_empty() {
                        out = Some(MenuAction::LoadWorld(trimmed));
                    }
                }
            });
        });

    ui.add_space(8.0);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 28, 36, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Import Minecraft Save (.mca) -> Streaming .aeth Archive")
                    .strong()
                    .size(13.5)
                    .color(Color32::from_rgb(138, 224, 250)),
            );
            ui.label(
                RichText::new("Point to any Java Edition save folder containing region/*.mca to convert and open it.")
                    .size(11.5)
                    .color(Color32::from_gray(180)),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Save Dir:").size(12.0));
                let w = (ui.available_width() - 10.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.import_mca_save_dir)
                        .desired_width(w)
                        .hint_text("saves/MyWorld"),
                );
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Out .aeth:").size(12.0));
                let edit_w = (ui.available_width() - 178.0).max(140.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.import_mca_out_dir)
                        .desired_width(edit_w)
                        .hint_text("worlds/my_world.aeth"),
                );
                let btn_text = if ctx.import_in_progress {
                    "Importing..."
                } else {
                    "Import .mca -> .aeth"
                };
                if ui_button(ui, btn_text, 166.0, 28.0, ButtonStyle::Primary).clicked()
                    && !ctx.import_in_progress
                {
                    let save_dir = state.import_mca_save_dir.trim().to_string();
                    let out_dir = state.import_mca_out_dir.trim().to_string();
                    if !save_dir.is_empty() && !out_dir.is_empty() {
                        out = Some(MenuAction::ImportMca { save_dir, out_dir });
                    }
                }
            });
        });

    out
}

fn draw_waypoints_page(
    ui: &mut egui::Ui,
    state: &mut MenuState,
    ctx: &MenuContext<'_>,
) -> Option<MenuAction> {
    let mut out = None;

    // Teleport to exact X / Y / Z coordinates
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 30, 40, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 74, 96)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Teleport to Coordinates")
                        .strong()
                        .size(13.5)
                        .color(Color32::from_rgb(144, 232, 255)),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui_button(ui, "Fill Current", 96.0, 24.0, ButtonStyle::Default).clicked() {
                        let [cx, cy, cz] = ctx.current_waypoint_pos;
                        state.teleport_x = format!("{cx:.1}");
                        state.teleport_y = format!("{cy:.1}");
                        state.teleport_z = format!("{cz:.1}");
                        state.local_status = None;
                    }
                });
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("X:");
                ui.add(egui::TextEdit::singleline(&mut state.teleport_x).desired_width(90.0));
                ui.label("Y:");
                ui.add(egui::TextEdit::singleline(&mut state.teleport_y).desired_width(90.0));
                ui.label("Z:");
                ui.add(egui::TextEdit::singleline(&mut state.teleport_z).desired_width(90.0));
                if ui_button(ui, "Teleport", 104.0, 26.0, ButtonStyle::Primary).clicked() {
                    match parse_teleport_coords(
                        &state.teleport_x,
                        &state.teleport_y,
                        &state.teleport_z,
                    ) {
                        Ok(pos) => {
                            state.local_status = None;
                            out = Some(MenuAction::Teleport {
                                pos,
                                target: [pos[0], pos[1], pos[2] - 16.0],
                                mode: *ctx.control_mode,
                            });
                        }
                        Err(err) => {
                            state.local_status = Some(err);
                        }
                    }
                }
            });
        });
    ui.add_space(8.0);

    // Add Current Pos as Waypoint panel
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 34, 46, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(66, 152, 190)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            let [cx, cy, cz] = ctx.current_waypoint_pos;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Add Current Position as Waypoint")
                        .strong()
                        .size(13.5)
                        .color(Color32::from_rgb(144, 232, 255)),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let persist_hint = if ctx.world_has_source_dir {
                        "Saves to bookmarks.json"
                    } else {
                        "Session waypoint (in-memory world)"
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "({cx:.1}, {cy:.1}, {cz:.1})  •  {persist_hint}"
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_gray(195)),
                        )
                        .wrap(),
                    );
                });
            });
            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                let remaining = ui.available_width();
                let name_w = (remaining * 0.34).clamp(120.0, 220.0);
                let sub_w = (remaining - name_w - 248.0).max(100.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_waypoint_name)
                        .desired_width(name_w)
                        .hint_text("Waypoint name"),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_waypoint_subtitle)
                        .desired_width(sub_w)
                        .hint_text("Optional note / description"),
                );
                if ui_button(
                    ui,
                    "Add Current Pos as Waypoint",
                    206.0,
                    28.0,
                    ButtonStyle::Primary,
                )
                .clicked()
                {
                    let name = state.new_waypoint_name.trim().to_string();
                    let final_name = if name.is_empty() {
                        format!("Waypoint #{}", ctx.world_bookmarks.len() + 1)
                    } else {
                        name
                    };
                    let subtitle = state.new_waypoint_subtitle.trim().to_string();
                    out = Some(MenuAction::AddCurrentWaypoint {
                        name: final_name,
                        subtitle,
                        tag: "Custom".to_string(),
                    });
                    state.new_waypoint_name.clear();
                    state.new_waypoint_subtitle.clear();
                }
            });
        });

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!(
                "Locations for '{}' ({} waypoints + spawn)",
                ctx.world_name,
                ctx.world_bookmarks.len()
            ))
            .strong()
            .size(13.0)
            .color(Color32::from_rgb(220, 232, 245)),
        );
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if !state.waypoint_filter.is_empty()
                && ui_button(ui, "Clear", 54.0, 22.0, ButtonStyle::Default).clicked()
            {
                state.waypoint_filter.clear();
            }
            ui.add(
                egui::TextEdit::singleline(&mut state.waypoint_filter)
                    .desired_width(180.0)
                    .hint_text("Filter waypoints..."),
            );
        });
    });
    ui.add_space(4.0);

    let query = state.waypoint_filter.trim().to_ascii_lowercase();
    let matches_query = |bm: &WorldBookmark| -> bool {
        if query.is_empty() {
            return true;
        }
        bm.name.to_ascii_lowercase().contains(&query)
            || bm.subtitle.to_ascii_lowercase().contains(&query)
            || bm.tag.to_ascii_lowercase().contains(&query)
    };

    let mut shown: Vec<&WorldBookmark> = Vec::with_capacity(ctx.world_bookmarks.len() + 1);
    if matches_query(ctx.world_spawn_bookmark) {
        shown.push(ctx.world_spawn_bookmark);
    }
    for bm in ctx.world_bookmarks {
        if matches_query(bm) {
            shown.push(bm);
        }
    }

    if shown.is_empty() {
        ui.label(
            RichText::new("No waypoints match that filter.")
                .italics()
                .color(Color32::from_gray(170)),
        );
        return out;
    }

    let columns = if ui.available_width() >= 680.0 { 2 } else { 1 };
    for row in shown.chunks(columns) {
        ui.columns(columns, |cells| {
            for (cell, bm) in cells.iter_mut().zip(row) {
                if let Some(act) = draw_waypoint_card(cell, bm, cell.available_width()) {
                    out = Some(act);
                }
            }
        });
        ui.add_space(6.0);
    }

    out
}

fn draw_waypoint_card(ui: &mut egui::Ui, bm: &WorldBookmark, width: f32) -> Option<MenuAction> {
    let mut out = None;
    let tag_text = if bm.tag.is_empty() {
        "Waypoint"
    } else {
        bm.tag.as_str()
    };
    let badge_color = match tag_text.to_ascii_lowercase().as_str() {
        "spawn" => Color32::from_rgb(42, 118, 96),
        "custom" => Color32::from_rgb(76, 86, 148),
        "boss" | "danger" => Color32::from_rgb(154, 48, 56),
        _ => Color32::from_rgb(48, 102, 134),
    };

    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 28, 37, 225))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width((width - 22.0).max(200.0));
            ui.horizontal(|ui| {
                egui::Frame::NONE
                    .fill(badge_color)
                    .corner_radius(CornerRadius::same(2))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tag_text)
                                .strong()
                                .size(11.0)
                                .color(Color32::from_rgb(248, 250, 255)),
                        );
                    });
                ui.add(
                    egui::Label::new(
                        RichText::new(&bm.name)
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(242, 246, 252)),
                    )
                    .wrap(),
                );
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("Y={:.0}", bm.pos[1]))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(154, 188, 214)),
                    );
                });
            });

            if !bm.subtitle.is_empty() {
                ui.label(
                    RichText::new(&bm.subtitle)
                        .size(11.5)
                        .color(Color32::from_gray(186)),
                );
            }

            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "{:.0}, {:.0}, {:.0}  •  {}",
                    bm.pos[0], bm.pos[1], bm.pos[2], bm.default_mode
                ))
                .monospace()
                .size(10.5)
                .color(Color32::from_gray(152)),
            );
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui_button(ui, "Fly [F1]", 72.0, 24.0, ButtonStyle::Default).clicked() {
                        out = Some(MenuAction::Teleport {
                            pos: bm.pos,
                            target: bm.target,
                            mode: ControlMode::Freecam,
                        });
                    }
                    ui.add_space(4.0);
                    if ui_button(ui, "Walk [F2]", 78.0, 24.0, ButtonStyle::Primary).clicked() {
                        out = Some(MenuAction::Teleport {
                            pos: bm.pos,
                            target: bm.target,
                            mode: ControlMode::Explorer,
                        });
                    }
                    ui.add_space(4.0);
                    if ui_button(ui, "Go", 44.0, 24.0, ButtonStyle::Default).clicked() {
                        out = Some(MenuAction::Teleport {
                            pos: bm.pos,
                            target: bm.target,
                            mode: bm.control_mode(),
                        });
                    }
                });
            });
        });

    out
}

fn draw_graphics_page(ui: &mut egui::Ui, state: &mut MenuState, ctx: &mut MenuContext<'_>) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 28, 36, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Rendering Pipeline & Atmospheric Sky")
                    .strong()
                    .size(14.5)
                    .color(Color32::from_rgb(138, 224, 250)),
            );
            ui.add_space(6.0);
            draw_quality_controls(
                ui,
                ctx.preset,
                ctx.quality,
                ctx.clouds_on,
                ctx.cloud_band_y,
                ctx.bloom_strength,
                ctx.fov_y_deg,
                &mut state.enable_sky_zones,
                ctx.manual_exposure,
                ctx.sun_elev_deg,
                ctx.sun_azim_deg,
                ctx.cycle_sun,
                ctx.sun_cycle_speed,
                ctx.sse_threshold,
                ctx.enable_hiz,
                ctx.fly_speed,
            );
        });

    ui.add_space(10.0);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 28, 36, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("LabPBR Resource Pack Directory")
                    .strong()
                    .size(14.5)
                    .color(Color32::from_rgb(138, 224, 250)),
            );
            ui.label(
                RichText::new("Provide a Minecraft resource pack directory containing assets/minecraft/textures/block/ (diffuse, _n.png, _s.png).")
                    .size(11.5)
                    .color(Color32::from_gray(185)),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let reserved = if ctx.has_resource_pack { 196.0 } else { 108.0 };
                let edit_w = (ui.available_width() - reserved).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.resource_pack_input)
                        .desired_width(edit_w)
                        .hint_text("optional LabPBR resource pack dir"),
                );
                if ui_button(ui, "Apply", 92.0, 28.0, ButtonStyle::Primary).clicked() {
                    state.apply_resource_pack = true;
                }
                if ctx.has_resource_pack
                    && ui_button(ui, "Clear", 82.0, 28.0, ButtonStyle::Default).clicked()
                {
                    state.clear_resource_pack = true;
                }
            });
        });
}

fn draw_controls_page(ui: &mut egui::Ui, ctx: &mut MenuContext<'_>) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Active Control Mode:")
                .strong()
                .color(Color32::from_rgb(218, 228, 240)),
        );
        for (mode, key) in [
            (ControlMode::Freecam, "F1"),
            (ControlMode::Explorer, "F2"),
            (ControlMode::Builder, "F4"),
        ] {
            let style = if *ctx.control_mode == mode {
                ButtonStyle::Active
            } else {
                ButtonStyle::Default
            };
            if ui_button(ui, &format!("{} [{key}]", mode.label()), 122.0, 28.0, style).clicked() {
                *ctx.control_mode = mode;
            }
        }
    });

    ui.add_space(8.0);
    let groups: &[(&str, &[(&str, &str)])] = &[
        (
            "Movement & Camera",
            &[
                ("W / A / S / D", "Move horizontally / Fly along camera view"),
                (
                    "Space / L-Shift",
                    "Ascend / Descend (Freecam) • Jump / Sprint (Explorer)",
                ),
                ("Left Ctrl", "4x Speed Boost (Freecam) • Sprint (Explorer)"),
                (
                    "Mouse Wheel",
                    "Logarithmic fly speed adjustment (0.5–2000 m/s)",
                ),
                (
                    "Right Drag / Tab",
                    "Orbit look or toggle locked FPS mouse capture",
                ),
            ],
        ),
        (
            "Modes, HUD & Atmosphere",
            &[
                (
                    "F1 / F2 / F4",
                    "Switch Freecam / Explorer (Walk) / Builder mode",
                ),
                ("F3", "Toggle Telemetry & Profiler HUD"),
                ("F5", "Toggle Quick Environment & Atmosphere Tweaks"),
                ("H", "Photo Mode (hide/show all HUD overlays)"),
                ("F12", "Save clean viewport screenshot to Pictures/Aetheris"),
                ("Q / E", "Lower / Raise Sun elevation angle"),
                ("Esc", "Open / Close Pause Menu or navigate Back"),
            ],
        ),
        (
            "Builder Mode Tools [F4]",
            &[
                ("1 – 9", "Select Hotbar material slot"),
                (
                    "LMB / RMB / MMB",
                    "Break / Place brush / Eyedropper pick block",
                ),
                (
                    "Single / Cube / Sphere",
                    "Brush shapes with Radius 1–5 slider",
                ),
                (
                    "Pos1 / Pos2 / Fill",
                    "Region selection & fill (up to 250k blocks)",
                ),
                (
                    "Copy / Rotate 90° / Paste",
                    "In-memory voxel clipboard schematic tools",
                ),
                ("Ctrl+Z / Ctrl+Y", "Undo / Redo up to 256 edit actions"),
                ("Ctrl+S", "Save edits to edits.aethdelta"),
            ],
        ),
    ];

    for (heading, rows) in groups {
        egui::Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(24, 28, 36, 220))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 84)))
            .corner_radius(CornerRadius::same(3))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(*heading)
                        .strong()
                        .size(14.0)
                        .color(Color32::from_rgb(138, 224, 250)),
                );
                ui.add_space(4.0);
                for (keys, desc) in *rows {
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(165.0, 18.0),
                            egui::Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.label(
                                    RichText::new(*keys)
                                        .monospace()
                                        .strong()
                                        .size(12.0)
                                        .color(Color32::from_rgb(255, 224, 120)),
                                );
                            },
                        );
                        ui.label(
                            RichText::new(*desc)
                                .size(12.0)
                                .color(Color32::from_gray(220)),
                        );
                    });
                }
            });
        ui.add_space(8.0);
    }
}

/// Clean slate-glass UI button with soft cyan accent on primary/active states.
fn ui_button(
    ui: &mut egui::Ui,
    label: &str,
    width: f32,
    height: f32,
    style: ButtonStyle,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::click());
    let hovered = response.hovered();
    let pressed = response.is_pointer_button_down_on();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let painter = ui.painter_at(rect);

    let (fill_idle, fill_hover, fill_press, border_idle, border_hover) = match style {
        ButtonStyle::Default => (
            Color32::from_rgba_unmultiplied(32, 38, 48, 220),
            Color32::from_rgba_unmultiplied(44, 56, 72, 235),
            Color32::from_rgba_unmultiplied(24, 30, 38, 240),
            Color32::from_rgba_unmultiplied(74, 88, 108, 160),
            Color32::from_rgba_unmultiplied(104, 196, 228, 210),
        ),
        ButtonStyle::Primary => (
            Color32::from_rgba_unmultiplied(34, 96, 124, 235),
            Color32::from_rgba_unmultiplied(46, 126, 160, 245),
            Color32::from_rgba_unmultiplied(24, 72, 94, 245),
            Color32::from_rgba_unmultiplied(88, 198, 232, 200),
            Color32::from_rgba_unmultiplied(136, 228, 255, 240),
        ),
        ButtonStyle::Active => (
            Color32::from_rgba_unmultiplied(40, 110, 138, 235),
            Color32::from_rgba_unmultiplied(54, 136, 168, 245),
            Color32::from_rgba_unmultiplied(28, 82, 104, 245),
            Color32::from_rgba_unmultiplied(108, 214, 242, 220),
            Color32::from_rgba_unmultiplied(156, 236, 255, 255),
        ),
    };

    let fill = if pressed {
        fill_press
    } else if hovered {
        fill_hover
    } else {
        fill_idle
    };
    let border = if hovered { border_hover } else { border_idle };

    painter.rect_filled(rect, CornerRadius::same(4), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, border),
        egui::StrokeKind::Inside,
    );

    let font_size = if height <= 26.0 {
        12.0
    } else if height <= 32.0 {
        13.0
    } else {
        14.5
    };
    let font = FontId::proportional(font_size);
    let text_col = if hovered {
        Color32::from_rgb(248, 252, 255)
    } else {
        Color32::from_rgb(228, 236, 245)
    };
    painter.text(rect.center(), Align2::CENTER_CENTER, label, font, text_col);

    response
}

fn draw_status_pill(ui: &mut egui::Ui, msg: &str) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 24, 34, 210))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(72, 188, 226)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(12, 5))
        .show(ui, |ui| {
            ui.label(
                RichText::new(msg)
                    .size(12.5)
                    .color(Color32::from_rgb(164, 232, 255)),
            );
        });
}

fn describe_world_entry(spec: &str) -> (String, &'static str, &'static str) {
    if spec == "showcase" {
        return (
            "Floating Citadel Showcase".to_string(),
            "BUILTIN",
            "LabPBR water pool, crystal pylon & temple arch",
        );
    }
    if spec == "flat" || spec == "flat_sandbox" {
        return (
            "Flat Sandbox World (256x256)".to_string(),
            "BUILTIN",
            "Open grass/stone builder world in memory",
        );
    }
    let path = Path::new(spec);
    let raw_name = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or(spec)
        .to_string();
    let manifest_path = path.join("manifest.json");
    if path.is_dir() && manifest_path.exists() {
        let display_name = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|val| val.get("name").and_then(|n| n.as_str()).map(str::to_string))
            .map(|manifest_name| {
                if manifest_name != raw_name {
                    format!("{manifest_name} ({raw_name})")
                } else {
                    manifest_name
                }
            })
            .unwrap_or(raw_name);
        (display_name, ".AETH", "Streaming LOD0-LOD5 voxel archive")
    } else if spec.to_ascii_lowercase().ends_with(".litematic") {
        (raw_name, ".LITEMATIC", "Imported Litematica schematic")
    } else if spec.to_ascii_lowercase().ends_with(".schem") {
        (raw_name, ".SCHEM", "Imported Sponge schematic")
    } else {
        (raw_name, "WORLD", "Custom voxel world")
    }
}

fn format_block_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn menu_state_defaults_and_teleport_parser_work() {
        let state = MenuState::default();
        assert_eq!(state.page, MenuPage::Home);
        assert!(state.enable_sky_zones);
        assert_eq!(
            parse_teleport_coords(" 12.5 ", "-560", " 48.0 ").unwrap(),
            [12.5, -560.0, 48.0]
        );
        assert!(parse_teleport_coords("abc", "0", "0").is_err());
        assert!(parse_teleport_coords("NaN", "0", "0").is_err());
    }

    #[test]
    fn world_bookmark_roundtrip_loads_and_saves_json() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("aetheris_menu_bm_{nanos}"));
        let bookmarks = vec![
            WorldBookmark {
                name: "Spawn Plaza".to_string(),
                subtitle: "Central overlook".to_string(),
                tag: "Hub".to_string(),
                pos: [0.0, 24.0, 64.0],
                target: [0.0, 12.0, 0.0],
                default_mode: "Explorer".to_string(),
            },
            WorldBookmark {
                name: "Sky Tower".to_string(),
                subtitle: "Aerial vantage".to_string(),
                tag: "Vista".to_string(),
                pos: [120.0, 420.0, -80.0],
                target: [0.0, 200.0, 0.0],
                default_mode: "Freecam".to_string(),
            },
        ];

        save_world_bookmarks(&tmp_dir, &bookmarks).unwrap();
        let loaded = load_world_bookmarks(&tmp_dir).unwrap();
        assert_eq!(loaded, bookmarks);
        assert_eq!(loaded[0].control_mode(), ControlMode::Explorer);
        assert_eq!(loaded[1].control_mode(), ControlMode::Freecam);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn load_world_bookmarks_returns_empty_when_file_missing() {
        let missing = std::env::temp_dir().join("aetheris_nonexistent_bookmarks_dir_12345");
        let loaded = load_world_bookmarks(&missing).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn format_block_count_adds_thousands_separators() {
        assert_eq!(format_block_count(0), "0");
        assert_eq!(format_block_count(999), "999");
        assert_eq!(format_block_count(1_073_503_761), "1,073,503,761");
    }

    #[test]
    fn parse_control_mode_handles_all_aliases() {
        assert_eq!(parse_control_mode("Explorer"), ControlMode::Explorer);
        assert_eq!(parse_control_mode("walk"), ControlMode::Explorer);
        assert_eq!(parse_control_mode("Builder"), ControlMode::Builder);
        assert_eq!(parse_control_mode("Freecam"), ControlMode::Freecam);
        assert_eq!(parse_control_mode("unknown"), ControlMode::Freecam);
    }
}
