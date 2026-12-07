# Contributing to Aetheris

Thanks for taking a look at Aetheris. Bug reports, shader fixes, performance wins, and platform compatibility patches are all welcome.

## Development Setup

You need:
- Rust stable toolchain (2024 edition)
- `glslc` from `shaderc` (or the Vulkan SDK) in `PATH`
- A Vulkan 1.3 driver and loader
- Wayland/X11 development headers on Linux

Run tests and checks before opening a PR:

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Note: some tests in `aetheris-vk` and `aetheris-app` create a headless Vulkan 1.3 context (`VkContext::new_headless()`). On machines without a Vulkan ICD, run the CPU-only crate tests instead:

```bash
cargo test -p aetheris-core -p aetheris-world -p aetheris-gfx
```

## Guidelines

- Keep crate boundaries clean (`aetheris-core` -> `aetheris-world`/`aetheris-gfx` -> `aetheris-vk` -> `aetheris-app`).
- Avoid hardcoding hardware-specific limits or local paths. Use `MemoryBudgets` and capability queries on `VkContext`.
- Keep changes focused and add unit tests for new world, LOD, or parser behavior.
- Match existing formatting (`cargo fmt --all`).
