# Changelog

## [0.1.0] - 2026-12-07

### Added
- Standalone 5-crate Rust 2024 + Vulkan 1.3 voxel engine (`aetheris-core`, `aetheris-world`, `aetheris-gfx`, `aetheris-vk`, `aetheris-app`).
- 64-bit world coordinates (`i64`/`f64`) with camera-relative `f32` rendering and infinite Reverse-Z depth.
- Sparse `32^3` uniform/paletted bricks, octree Mega-LOD (`LOD0`-`LOD5`) with zero-hole atomic swaps, and `.aeth` / `.aethdelta` streaming archives.
- Deferred Vulkan 1.3 renderer with Hillaire sky LUTs, volumetric clouds, 4-cascade CSM, half-res GTAO, coarse `64^3` voxel GI, froxel fog, SSR/caustics water, TAA, bloom, and AgX tonemapping.
- Minecraft `.mca`, `.litematic`, and `.schem` importers plus LabPBR resource pack overrides.
- Interactive `Freecam`, `Explorer`, and `Builder` modes, main menu/bookmarks, F3 overlay, headless benchmark mode, and JSON-RPC 2.0 server (`--rpc-stdio`, `--rpc-tcp`).
- Adaptive RAM/VRAM budget scaling (`MemoryBudgets::for_hardware`), GPU selection (`--gpu` / `AETHERIS_GPU`), and capability-gated Vulkan initialization.
