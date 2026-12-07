//! Native Vulkan 1.3 renderer, GPU mega-buffer arena,
//! Hi-Z occlusion culling, CSM/GTAO/GI/Volumetrics/Water/TAA/Bloom/AgX, and egui.

pub mod arena;
pub mod context;
pub mod egui_vk;
pub mod mesher;
pub mod renderer;
pub mod swapchain;
pub mod vk_helpers;

pub use arena::{ArenaMeshHandle, MeshArena};
pub use ash::vk;
pub use context::{VkContext, VramStats};
pub use mesher::{BrickMesh, VoxelVertex, mesh_brick, mesh_brick_with_neighbors};
pub use renderer::{AetherisRenderer, FrameGpuStats, SkyZone};
pub use swapchain::VkSwapchain;
