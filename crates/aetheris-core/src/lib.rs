//! Core primitives, coordinates, materials, camera, and hardware budget tracking for Aetheris.

pub mod block;
pub mod camera;
pub mod coords;
pub mod memory;
pub mod quality;

pub use block::{
    BlockId, BlockShape, MaterialDef, MaterialGpu, MaterialRegistry, PaletteManifest,
    TexturePattern,
};
pub use camera::Camera;
pub use coords::{
    BRICK_SIZE, BRICK_SIZE_F64, BRICK_SIZE_I64, BRICK_VOLUME, BrickCoord, WorldPos,
    camera_relative_f32, perspective_infinite_reverse_z, split_block_coord,
};
pub use memory::{
    MemoryBudgets, TelemetrySnapshot, bytes_to_mib, detect_system_ram_bytes, read_process_rss_bytes,
};
pub use quality::{QualityConfig, QualityPreset};
