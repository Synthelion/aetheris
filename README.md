<p align="center">
  <img src="packaging/aetheris.svg" alt="Aetheris" width="96"/>
</p>
<h1 align="center">Aetheris</h1>

<p align="center">
  <a href="https://github.com/Synthelion/aetheris/actions/workflows/ci.yml"><img src="https://github.com/Synthelion/aetheris/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2024-orange?logo=rust" alt="Rust 2024"/></a>
  <a href="https://www.vulkan.org/"><img src="https://img.shields.io/badge/Vulkan-1.3-AC162C?logo=vulkan" alt="Vulkan 1.3"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/></a>
</p>

<p align="center">
  64-bit Rust and Vulkan 1.3 voxel engine built for multi-kilometer worlds and sandbox editing.
</p>

<p align="center">
  <img src="docs/screenshots/citadel_overview.jpg" alt="Aetheris Floating Citadel Overview" width="98%"/>
</p>
<p align="center">
  <img src="docs/screenshots/reflecting_pool.jpg" alt="Reflecting Pool and Water Caustics" width="49%"/>
  <img src="docs/screenshots/colonnade_shadows.jpg" alt="Colonnade Shadows and Lighting" width="49%"/>
</p>

**Experimental:** Aetheris is under development. The archive format and RPC API may change before a stable release.

## Features

- **Coordinates**: `i64` block positions on an `i32` brick grid, `f64` camera space, camera-relative `f32` rendering and infinite Reverse-Z depth (`VK_FORMAT_D32_SFLOAT`).
- **Silhouette-preserving Mega-LOD (`LOD0`..`LOD5`)**: sparse `32^3` uniform/paletted bricks with LZ4 compression, coverage-preserving downsampling, zero-hole atomic parent/child swaps, background async meshing, and GPU frustum + Reverse-Z Hi-Z indirect culling (`vkCmdDrawIndexedIndirectCount`).
- **Vulkan 1.3 render pipeline**:
  - Hillaire sky transmittance, multi-scattering, sky-view, and 3D aerial perspective LUTs.
  - Half-resolution temporal 3D volumetric cumulus and cirrus clouds.
  - 4-cascade CSM with blocker-search penumbras, staggered far-cascade updates, and optional per-zone `SkyZone` clip planes (`gl_ClipDistance`).
  - Async `64^3` voxel GI bounce grid, half-res GTAO, froxel volumetric fog, crepuscular sun shafts, and LabPBR textures.
  - Reflective/refractive water with Gerstner micro-normals, screen-space reflections, Beer-Lambert absorption, and seabed caustics.
  - TAA, physical bloom pyramid, histogram auto-exposure, and AgX tonemapping.
- **Adaptive hardware scaling**: detects host RAM and Vulkan `DEVICE_LOCAL` VRAM at startup to scale RSS limits, brick LRU cache size, and GPU mega-buffer capacities (with env overrides and `--gpu` device selection).
- **Minecraft compatibility**: import `.mca` Anvil saves into streaming `.aeth` archives or load `.litematic` and Sponge `.schem` schematics directly, with non-destructive `.aethdelta` edits and LabPBR resource packs.
- **Interactive and headless modes**: built-in sidebar Title Screen and Pause Menu, `Freecam`, `Explorer` (AABB collision + step-up), `Builder` (raycast edit, searchable block palette, brushes, undo/redo), coordinate teleport, Time-of-Day presets, `F3` telemetry HUD, `H` Photo Mode, `F12` clean viewport screenshots, headless benchmark mode, and JSON-RPC 2.0 server (`--rpc-stdio` / `--rpc-tcp`).

## Architecture

5-crate Rust 2024 workspace (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

| Crate | Role |
|---|---|
| `crates/aetheris-core` | 64-bit coordinates, Reverse-Z `Camera`, `MaterialRegistry`, quality presets, adaptive `MemoryBudgets` |
| `crates/aetheris-world` | `32^3` sparse bricks, Mega-LOD octree, `.aeth` / `.aethdelta`, `.mca`/`.litematic`/`.schem` importers, raycast, coarse GI |
| `crates/aetheris-gfx` | `glslc` SPIR-V shader build, GPU uniform layouts, LabPBR procedural and resource-pack texture arrays |
| `crates/aetheris-vk` | Vulkan 1.3 context/swapchain (`ash` + `gpu-allocator`), mega-buffer arena, greedy mesher with smooth AO, render graph, `egui` backend |
| `crates/aetheris-app` | CLI, `winit` loop, menus/bookmarks, `Freecam`/`Explorer`/`Builder`, `F3` HUD, headless benchmark & JSON-RPC 2.0 server |

Additional documentation:
- [docs/WORLD_FORMATS.md](docs/WORLD_FORMATS.md): `.aeth` archives, `.aethdelta`, `sky_zones.json`, Minecraft imports, LabPBR packs
- [docs/RPC_API.md](docs/RPC_API.md): JSON-RPC 2.0 automation API

## Prerequisites

- **Rust**: stable toolchain (2024 edition)
- **Vulkan 1.3**: a loader and driver with dynamic rendering, synchronization2, multiDrawIndirect, drawIndirectCount, drawIndirectFirstInstance, shaderClipDistance and shaderDemoteToHelperInvocation.
- **Shader compiler**: `glslc` (from `shaderc` or the Vulkan SDK) in `PATH` (or set `GLSLC`)
- **Linux windowing libraries** (Wayland + X11):

```bash
# Arch Linux
sudo pacman -S rust shaderc vulkan-icd-loader wayland libxkbcommon libx11

# Ubuntu / Debian
sudo apt install glslc libvulkan-dev libwayland-dev libxkbcommon-dev libx11-dev libxcursor-dev libxi-dev libxrandr-dev pkg-config

# Fedora
sudo dnf install glslc vulkan-loader-devel wayland-devel libxkbcommon-devel libX11-devel libXcursor-devel libXi-devel libXrandr-devel
```

## Tested hardware

| Linux x86_64 | Coverage |
| --- | --- |
| NVIDIA GeForce RTX 3050 | Interactive and headless rendering, synchronization validation on all four presets (headless) |
| Mesa Lavapipe (CPU) | Headless rendering only; not a performance target |
| AMD RADV / Intel ANV | Not yet verified |

## Known limitations

- Block coordinates range from -68,719,476,736 to 68,719,476,735 on each axis. The six LOD levels use voxels from 1 to 32 m.
- Import requires a new output directory. Keep backups. Builder edits are separate from the base world; see [save locations and import limits](docs/WORLD_FORMATS.md).
- RPC is for trusted local clients only. It has no authentication and can write files. Prefer [stdio](docs/RPC_API.md).
- Only Linux x86_64 has been tested. A Vulkan 1.3 version string alone does not guarantee all required features.

## Build and Run

```bash
# Run workspace unit and Vulkan headless tests
cargo test --workspace --locked

# Build optimized release binary
cargo build --release --locked

# Launch Main Menu / World Switcher (scans XDG world dirs and ./worlds)
./target/release/aetheris --menu --width 1920 --height 1080 --preset high

# Launch built-in procedural worlds directly
./target/release/aetheris --world showcase --width 1920 --height 1080 --preset high
./target/release/aetheris --world flat --preset high

# Select a specific GPU by name substring (or set AETHERIS_GPU)
./target/release/aetheris --world showcase --gpu "Radeon"

# Convert a Minecraft Anvil world into a streaming .aeth archive
./target/release/aetheris --import-mca /path/to/save --aeth-out ./worlds/my_world.aeth

# Headless render + telemetry JSON
./target/release/aetheris --headless --world showcase \
  --width 1920 --height 1080 --frames 60 --preset high \
  --screenshot shot.png --metrics-json metrics.json

# Headless JSON-RPC 2.0 API (stdin/stdout)
./target/release/aetheris --rpc-stdio --world showcase --width 1280 --height 720
```

### Explore the Floating Citadel

Run `./target/release/aetheris --world showcase --menu`. Open **Waypoints & Teleport** and select **Go** to visit the Reflecting Court, West Gallery, Crystal Hall, Eastern Falls or High Gardens. Press `Esc` to choose another view. No world download or resource pack is required.

To reproduce the sunset view above with an unedited world:

```bash
./target/release/aetheris --world showcase --headless --width 1920 --height 1080 \
  --camera 47,57,171 --target 0,33,0 --sun-elevation 9 --sun-azimuth 210 \
  --preset high --frames 30 --screenshot citadel.png
```

### Controls

| Input | Action |
|---|---|
| `W` `A` `S` `D` | Move (`Freecam` / `Explorer` / `Builder`) |
| `Space` / `Left Shift` | Ascend / Descend (`Freecam` & `Builder`) or Jump / Sprint (`Explorer`) |
| `Left Ctrl` | 4x flight speed boost (`Freecam` / `Builder`) |
| `Mouse Wheel` | Adjust flight speed logarithmically |
| `Tab` | Toggle mouse cursor lock |
| `F1` / `F2` / `F4` | Switch mode: `Freecam` / `Explorer` / `Builder` |
| `F3` | Toggle telemetry HUD |
| `F5` | Toggle Quick Environment Tweaks |
| `H` | Toggle Photo Mode (hide/show all HUD overlays) |
| `F12` | Save clean viewport screenshot to Pictures/Aetheris |
| `Q` / `E` | Lower / raise sun elevation |
| `1`..`9` | Select hotbar slot (`Builder`) |
| `LMB` / `RMB` | Break / place block (`Builder`, or click viewport to lock cursor) |
| `Ctrl+Z` / `Ctrl+Y` / `Ctrl+S` | Undo / Redo / Save `.aethdelta` edits (`Builder`) |
| `Esc` | Pause menu / release cursor |

## Desktop Installation (Linux)

Install `aetheris`, desktop entry, and icons into `~/.local/`:

```bash
./packaging/install-user.sh
```

An Arch [PKGBUILD](packaging/PKGBUILD) and [aetheris.desktop](packaging/aetheris.desktop) are also in `packaging/`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Aetheris source code is licensed under the [MIT License](LICENSE). Dependencies retain their own licenses. Binary redistributors must include the applicable notices, including the font licenses in `epaint_default_fonts` (MIT, OFL 1.1 and Ubuntu Font Licence 1.0).
