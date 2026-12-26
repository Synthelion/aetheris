//! Builder edit brushes, bounded undo/redo history, and 3D voxel clipboard.

use crate::stream::AethStreamWorld;
use aetheris_core::BlockId;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Sculpting/painting brush volume shape.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrushShape {
    Single,
    Cube,
    Sphere,
}

/// Reversible batch of voxel edits `(world_pos, old_id, new_id)`.
#[derive(Clone, Debug)]
pub struct EditAction {
    pub changes: Vec<([i64; 3], BlockId, BlockId)>,
}

/// Bounded FIFO-evicting undo/redo stack over `AethStreamWorld`.
#[derive(Clone, Debug)]
pub struct EditHistory {
    undo: VecDeque<EditAction>,
    redo: VecDeque<EditAction>,
    max_depth: usize,
}

impl EditHistory {
    /// Create a new edit history retaining at most `max_depth` undo steps.
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: VecDeque::new(),
            max_depth,
        }
    }

    /// Record a completed `EditAction`, clearing any redo branch.
    /// Empty actions (`changes.is_empty()`) are ignored.
    pub fn push(&mut self, action: EditAction) {
        if action.changes.is_empty() {
            return;
        }
        self.redo.clear();
        if self.max_depth == 0 {
            return;
        }
        while self.undo.len() >= self.max_depth {
            self.undo.pop_front();
        }
        self.undo.push_back(action);
    }

    /// Revert the most recent edit action against `world`, pushing it to `redo`.
    /// Returns the number of blocks modified, or `None` if `undo` is empty.
    pub fn undo(&mut self, world: &mut AethStreamWorld) -> Option<usize> {
        let action = self.undo.pop_back()?;
        let revert_edits: Vec<([i64; 3], BlockId)> = action
            .changes
            .iter()
            .rev()
            .map(|&(pos, old_id, _)| (pos, old_id))
            .collect();
        let applied = world.apply_block_edits(&revert_edits);
        self.redo.push_back(action);
        Some(applied.len())
    }

    /// Re-apply the most recently undone edit action against `world`.
    /// Returns the number of blocks modified, or `None` if `redo` is empty.
    pub fn redo(&mut self, world: &mut AethStreamWorld) -> Option<usize> {
        let action = self.redo.pop_back()?;
        let forward_edits: Vec<([i64; 3], BlockId)> = action
            .changes
            .iter()
            .map(|&(pos, _, new_id)| (pos, new_id))
            .collect();
        let applied = world.apply_block_edits(&forward_edits);
        self.undo.push_back(action);
        Some(applied.len())
    }

    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }
}

/// Axis-aligned 3D voxel region buffer supporting copy, 90-degree Y rotation, and paste.
#[derive(Clone, Debug)]
pub struct VoxelClipboard {
    /// Region dimensions `[size_x, size_y, size_z]`.
    pub size: [i64; 3],
    /// Flat row-major voxel storage indexed by `x + size_x * (z + size_z * y)`.
    pub blocks: Vec<BlockId>,
}

impl VoxelClipboard {
    /// Copy an inclusive `[min..=max]` cuboid from `world` (normalizing per-axis order).
    pub fn copy_from(world: &mut AethStreamWorld, min: [i64; 3], max: [i64; 3]) -> Self {
        let lo = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
        let hi = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];
        let sx = hi[0] - lo[0] + 1;
        let sy = hi[1] - lo[1] + 1;
        let sz = hi[2] - lo[2] + 1;

        let mut blocks = Vec::with_capacity((sx * sy * sz) as usize);
        for y in lo[1]..=hi[1] {
            for z in lo[2]..=hi[2] {
                for x in lo[0]..=hi[0] {
                    blocks.push(world.get_block(x, y, z));
                }
            }
        }

        Self {
            size: [sx, sy, sz],
            blocks,
        }
    }

    /// Rotate the clipboard contents by +90 degrees (counter-clockwise looking down `-Y`)
    /// around the vertical Y axis: `(x, y, z) -> (z, y, size_x - 1 - x)`.
    pub fn rotate_y_90(&mut self) {
        let [sx, sy, sz] = self.size;
        if sx <= 0 || sy <= 0 || sz <= 0 || self.blocks.is_empty() {
            return;
        }
        let new_size = [sz, sy, sx];
        let mut rotated = vec![BlockId::AIR; self.blocks.len()];
        for y in 0..sy {
            for z in 0..sz {
                for x in 0..sx {
                    let src_idx = (x + sx * (z + sz * y)) as usize;
                    let nx = z;
                    let nz = sx - 1 - x;
                    let dst_idx = (nx + new_size[0] * (nz + new_size[2] * y)) as usize;
                    rotated[dst_idx] = self.blocks[src_idx];
                }
            }
        }
        self.size = new_size;
        self.blocks = rotated;
    }

    /// Paste the clipboard into `world` with its minimum corner placed at `origin`.
    pub fn paste_into(&self, world: &mut AethStreamWorld, origin: [i64; 3]) -> EditAction {
        let [sx, sy, sz] = self.size;
        if sx <= 0 || sy <= 0 || sz <= 0 || self.blocks.is_empty() {
            return EditAction {
                changes: Vec::new(),
            };
        }

        let mut edits = Vec::with_capacity(self.blocks.len());
        for y in 0..sy {
            for z in 0..sz {
                for x in 0..sx {
                    let idx = (x + sx * (z + sz * y)) as usize;
                    edits.push((
                        [origin[0] + x, origin[1] + y, origin[2] + z],
                        self.blocks[idx],
                    ));
                }
            }
        }

        let changes = world.apply_block_edits(&edits);
        EditAction { changes }
    }
}

/// Collect world block coordinates covered by `shape` centered at `center` with `radius`.
pub fn collect_brush_coords(center: [i64; 3], shape: BrushShape, radius: i64) -> Vec<[i64; 3]> {
    match shape {
        BrushShape::Single => vec![center],
        BrushShape::Cube => {
            let r = radius.max(0);
            let side = (2 * r + 1) as usize;
            let mut out = Vec::with_capacity(side * side * side);
            for dy in -r..=r {
                for dz in -r..=r {
                    for dx in -r..=r {
                        out.push([center[0] + dx, center[1] + dy, center[2] + dz]);
                    }
                }
            }
            out
        }
        BrushShape::Sphere => {
            let r = radius.max(0);
            let r2 = (r as i128) * (r as i128);
            let mut out = Vec::new();
            for dy in -r..=r {
                let dy2 = (dy as i128) * (dy as i128);
                for dz in -r..=r {
                    let dz2 = (dz as i128) * (dz as i128);
                    if dy2 + dz2 > r2 {
                        continue;
                    }
                    for dx in -r..=r {
                        let dx2 = (dx as i128) * (dx as i128);
                        if dx2 + dy2 + dz2 <= r2 {
                            out.push([center[0] + dx, center[1] + dy, center[2] + dz]);
                        }
                    }
                }
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::VoxelWorld;
    use aetheris_core::MaterialRegistry;

    #[test]
    fn edit_history_undo_redo_and_clears_redo_on_push() {
        let mut stream = AethStreamWorld::from_voxel_world(
            VoxelWorld::new(),
            MaterialRegistry::new(),
            "history_test",
        );
        let mut history = EditHistory::new(16);

        let c1 =
            stream.apply_block_edits(&[([0, 0, 0], BlockId::STONE), ([1, 0, 0], BlockId::STONE)]);
        history.push(EditAction { changes: c1 });
        let c2 = stream.apply_block_edits(&[([0, 0, 0], BlockId::GOLD_TRIM)]);
        history.push(EditAction { changes: c2 });

        assert_eq!(history.undo_len(), 2);
        assert_eq!(history.redo_len(), 0);
        assert_eq!(stream.get_block(0, 0, 0), BlockId::GOLD_TRIM);

        // Undo second edit
        assert_eq!(history.undo(&mut stream), Some(1));
        assert_eq!(stream.get_block(0, 0, 0), BlockId::STONE);
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.redo_len(), 1);

        // Redo restores GOLD_TRIM
        assert_eq!(history.redo(&mut stream), Some(1));
        assert_eq!(stream.get_block(0, 0, 0), BlockId::GOLD_TRIM);
        assert_eq!(history.undo_len(), 2);
        assert_eq!(history.redo_len(), 0);

        // Undo both, then push a new action and verify redo clears
        assert_eq!(history.undo(&mut stream), Some(1));
        assert_eq!(history.undo(&mut stream), Some(2));
        assert_eq!(stream.get_block(0, 0, 0), BlockId::AIR);
        assert_eq!(stream.get_block(1, 0, 0), BlockId::AIR);
        assert_eq!(history.redo_len(), 2);

        let c3 = stream.apply_block_edits(&[([5, 5, 5], BlockId::CARVED_MARBLE)]);
        history.push(EditAction { changes: c3 });
        assert_eq!(history.undo_len(), 1);
        assert_eq!(history.redo_len(), 0);
        assert!(history.redo(&mut stream).is_none());
    }

    #[test]
    fn clipboard_copy_rotate_y_90_and_paste() {
        let mut stream = AethStreamWorld::from_voxel_world(
            VoxelWorld::new(),
            MaterialRegistry::new(),
            "clipboard_test",
        );
        // Asymmetric 3x2x1 pattern in [0..=2, 0..=1, 0..=0]
        stream.set_block(0, 0, 0, BlockId::GOLD_TRIM);
        stream.set_block(1, 0, 0, BlockId::STONE);
        stream.set_block(2, 0, 0, BlockId::CARVED_MARBLE);
        stream.set_block(2, 1, 0, BlockId::LANTERN_WARM);

        let mut clip = VoxelClipboard::copy_from(&mut stream, [0, 0, 0], [2, 1, 0]);
        assert_eq!(clip.size, [3, 2, 1]);

        clip.rotate_y_90();
        assert_eq!(clip.size, [1, 2, 3]);

        // Paste at (10, 0, 10)
        let action = clip.paste_into(&mut stream, [10, 0, 10]);
        assert_eq!(action.changes.len(), 4);

        // (x, y, z) -> (z, y, sx - 1 - x): sx = 3
        // (0,0,0) -> (0,0,2) = GOLD_TRIM
        // (1,0,0) -> (0,0,1) = STONE
        // (2,0,0) -> (0,0,0) = CARVED_MARBLE
        // (2,1,0) -> (0,1,0) = LANTERN_WARM
        assert_eq!(stream.get_block(10, 0, 12), BlockId::GOLD_TRIM);
        assert_eq!(stream.get_block(10, 0, 11), BlockId::STONE);
        assert_eq!(stream.get_block(10, 0, 10), BlockId::CARVED_MARBLE);
        assert_eq!(stream.get_block(10, 1, 10), BlockId::LANTERN_WARM);

        // 3 more rotations bring it back to original orientation
        clip.rotate_y_90();
        clip.rotate_y_90();
        clip.rotate_y_90();
        assert_eq!(clip.size, [3, 2, 1]);
        let _ = clip.paste_into(&mut stream, [20, 0, 20]);
        assert_eq!(stream.get_block(20, 0, 20), BlockId::GOLD_TRIM);
        assert_eq!(stream.get_block(21, 0, 20), BlockId::STONE);
        assert_eq!(stream.get_block(22, 0, 20), BlockId::CARVED_MARBLE);
        assert_eq!(stream.get_block(22, 1, 20), BlockId::LANTERN_WARM);
    }

    #[test]
    fn brush_coords_cover_single_cube_sphere() {
        assert_eq!(
            collect_brush_coords([1, 2, 3], BrushShape::Single, 5),
            vec![[1, 2, 3]]
        );
        assert_eq!(
            collect_brush_coords([0, 0, 0], BrushShape::Cube, 1).len(),
            27
        );
        let sphere = collect_brush_coords([0, 0, 0], BrushShape::Sphere, 2);
        assert!(sphere.contains(&[2, 0, 0]));
        assert!(!sphere.contains(&[2, 1, 0])); // 4 + 1 = 5 > 4
        assert!(sphere.contains(&[1, 1, 1])); // 1 + 1 + 1 = 3 <= 4
    }
}
