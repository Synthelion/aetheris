//! Sparse 32^3 voxel storage, world management, Minecraft importers, LOD downsampling,
//! `.aeth` archive conversion, and streaming LRU cache.

pub mod aeth;
pub mod brick;
pub mod edit;
pub mod gi_grid;
pub mod lod;
pub mod mc_import;
pub mod nbt;
pub mod raycast;
pub mod showcase;
pub mod stream;
pub mod world;

pub use aeth::{
    AethIndexEntry, AethManifest, convert_mca_dir_to_aeth, read_aeth_index, write_aeth_index,
};
pub use brick::{Brick, BrickStorage};
pub use edit::{BrushShape, EditAction, EditHistory, VoxelClipboard, collect_brush_coords};
pub use gi_grid::{CoarseGiVolume, GI_GRID_CELLS, GI_GRID_DIM, build_coarse_gi_volume};
pub use lod::{LodCoord, downsample_2x2x2_bricks};
pub use mc_import::{
    format_block_state_nbt, import_mca_region_file, load_litematic_file, load_schem_file,
};
pub use nbt::{NbtValue, parse_gzip_nbt, parse_nbt, parse_zlib_nbt};
pub use raycast::{RaycastHit, raycast_voxel};
pub use showcase::generate_showcase_world;
pub use stream::AethStreamWorld;
pub use world::{VoxelWorld, WorldStats};
