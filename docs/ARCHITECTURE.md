# Aetheris Architecture

Aetheris is a 64-bit Rust (2024 edition) and Vulkan 1.3 (`ash` + `gpu-allocator`) voxel engine designed for multi-kilometer worlds.

## 1. Workspace Crates

```text
aetheris/
├── Cargo.toml
├── packaging/                     # Desktop entry, icons, install script, PKGBUILD
├── docs/                          # Architecture, world formats, RPC API, screenshots
└── crates/
    ├── aetheris-core/             # 64-bit coords, Camera, MaterialRegistry, QualityPreset, MemoryBudgets
    ├── aetheris-world/            # 32^3 bricks, Mega-LOD octree, .aeth/.aethdelta, Minecraft importers
    ├── aetheris-gfx/              # build.rs (glslc -> SPIR-V), UBO/SSBO layouts, LabPBR texture arrays
    ├── aetheris-vk/               # VkContext, VkSwapchain, MeshArena, greedy mesher, render graph, egui
    └── aetheris-app/              # CLI, winit loop, menus, Freecam/Explorer/Builder, F3 HUD, JSON-RPC 2.0
```

Dependency DAG:
- `aetheris-core` -> `glam`, `bytemuck`, `serde`, `ahash`
- `aetheris-world` -> `aetheris-core`
- `aetheris-gfx` -> `aetheris-core`
- `aetheris-vk` -> `aetheris-core`, `aetheris-world`, `aetheris-gfx`
- `aetheris-app` -> `aetheris-core`, `aetheris-world`, `aetheris-gfx`, `aetheris-vk`

## 2. Coordinates and Precision

- **World space**: right-handed Y-up (`+X` East, `+Y` Up, `+Z` South). Integer block positions use `i64` (`[x, y, z]`). Each axis must fit a signed 32-bit brick index after floor division by 32. Camera and physics use `DVec3` (`f64`).
- **Camera-relative rendering**: the GPU never receives absolute world coordinates in `f32`. Each brick mesh stores a `DVec3` origin, and the CPU passes `(brick_origin - camera.pos).as_vec3()` per draw. The view matrix holds rotation only.
- **Infinite Reverse-Z**: `VK_FORMAT_D32_SFLOAT` cleared to `0.0` with `VK_COMPARE_OP_GREATER_OR_EQUAL`, near plane `0.1 m`, and `far = infinity`. This keeps depth precision uniform from centimeter close-ups out to multi-kilometer silhouettes.

## 3. Sparse Bricks and Streaming Format

- **Bricks**: `32 x 32 x 32` voxels (`32,768` blocks, `x + 32 * z + 1024 * y`).
- **Storage (`BrickStorage`)**:
  - `Uniform(BlockId)`: 4-byte payload for solid or empty regions.
  - `Paletted`: bit-packed `u64` words (`1, 2, 4, 8, 12, 16` bits per voxel) with LZ4 compression on disk.
- **`.aeth` and `.aethdelta`**: `.aeth` stores per-LOD brick packs (`lod_<N>.aethpack`) and sorted indices (`lod_<N>.aethidx`). Live edits are kept in an in-memory overlay and saved separately using [per-world paths](WORLD_FORMATS.md).

## 4. Silhouette-Preserving Mega-LOD

Octree levels `LOD0`..`LOD5` represent `1 m`..`32 m` voxels:
1. **Coverage preservation**: `2x2x2` downsampling keeps solid cells based on occupancy and isolated feature salience so thin towers and arches do not vanish.
2. **Material salience**: emissives, trim, and roof blocks outrank generic stone during downsampling.
3. **Zero-hole atomic swaps**: parent/child transitions wait in a staging `ready_slots` pool until all 8 sibling bricks (or empty markers) are uploaded before retiring the parent.
4. **Async workers**: background threads load/decompress bricks and run greedy meshing with 4-corner smooth AO.

## 5. Adaptive Hardware Scaling

At startup, `VkContext` selects the highest-scoring Vulkan 1.3 device supporting `dynamic_rendering`, `synchronization2`, `multi_draw_indirect`, `draw_indirect_count`, `draw_indirect_first_instance`, `shader_clip_distance`, and `shader_demote_to_helper_invocation` (or a device matched by `--gpu` / `AETHERIS_GPU`).

`MemoryBudgets::for_hardware` scales limits to detected host RAM (`/proc/meminfo` on Linux) and device-local VRAM:
- Process RSS ceiling and soft eviction threshold
- Brick LRU cache byte budget
- GPU vertex/index mega-buffer capacities (`320/128 MiB` up to `1024/384 MiB`)

Optional overrides: `AETHERIS_RAM_BUDGET_MIB`, `AETHERIS_VRAM_BUDGET_MIB`, and `AETHERIS_BRICK_CACHE_MIB`.

## 6. Vulkan 1.3 Render Graph

1. **Atmosphere LUTs**: Hillaire transmittance, multi-scatter, sky-view, and 3D aerial perspective compute passes.
2. **Hi-Z & GPU Culling**: `1024x512` Reverse-Z depth pyramid + compute frustum/occlusion culling writing `vkCmdDrawIndexedIndirectCount` buffers.
3. **4-Cascade CSM**: `1024`..`2048` shadow maps with far-cascade caching and optional `SkyZone` clip distances (`gl_ClipDistance`).
4. **G-Buffer & Volumetrics**: packed LabPBR G-buffer, half-res GTAO, async `64^3` voxel GI bounce volume, half-res temporal volumetric clouds, and froxel fog.
5. **Lighting & Water**: deferred PBR + PCSS shadows + crepuscular shafts, followed by forward Gerstner-normal water with Beer-Lambert absorption, seabed caustics, and SSR.
6. **Post-Processing**: TAA, physical bloom pyramid, histogram auto-exposure, AgX tonemapping, and `egui` overlay.
