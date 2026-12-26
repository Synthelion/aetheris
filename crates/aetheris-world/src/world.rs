//! Sparse brick-hashed voxel world supporting arbitrary 64-bit coordinates.

use crate::brick::Brick;
use aetheris_core::{BRICK_SIZE_I64, BlockId, BrickCoord, split_block_coord};
use ahash::AHashMap;

#[derive(Clone, Debug, Default)]
pub struct WorldStats {
    pub total_bricks: usize,
    pub uniform_bricks: usize,
    pub paletted_bricks: usize,
    pub brick_ram_bytes: usize,
}

/// Sparse voxel world indexed by `BrickCoord` (`32^3` bricks).
#[derive(Clone, Debug, Default)]
pub struct VoxelWorld {
    bricks: AHashMap<BrickCoord, Brick>,
}

impl VoxelWorld {
    pub fn new() -> Self {
        Self {
            bricks: AHashMap::new(),
        }
    }

    #[inline]
    pub fn get_block(&self, x: i64, y: i64, z: i64) -> BlockId {
        let Some((coord, [lx, ly, lz])) = split_block_coord(x, y, z) else {
            return BlockId::AIR;
        };
        match self.bricks.get(&coord) {
            Some(brick) => brick.get(lx, ly, lz),
            None => BlockId::AIR,
        }
    }

    pub fn set_block(&mut self, x: i64, y: i64, z: i64, block: BlockId) {
        let Some((coord, [lx, ly, lz])) = split_block_coord(x, y, z) else {
            return;
        };
        if block.is_air() && !self.bricks.contains_key(&coord) {
            return;
        }
        let brick = self
            .bricks
            .entry(coord)
            .or_insert_with(|| Brick::new_uniform(BlockId::AIR));
        brick.set(lx, ly, lz, block);
    }

    /// Fill an axis-aligned inclusive box `[min..=max]`, creating uniform bricks
    /// in `O(1)` time wherever an entire `32^3` brick lies inside the box.
    pub fn fill_box(&mut self, min: [i64; 3], max: [i64; 3], block: BlockId) {
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return;
        }
        let Some((start, _)) = split_block_coord(min[0], min[1], min[2]) else {
            return;
        };
        let Some((end, _)) = split_block_coord(max[0], max[1], max[2]) else {
            return;
        };
        let [bx0, by0, bz0] = start.0.to_array();
        let [bx1, by1, bz1] = end.0.to_array();

        for by in by0..=by1 {
            let wy0 = by as i64 * BRICK_SIZE_I64;
            let wy1 = wy0 + BRICK_SIZE_I64 - 1;
            let full_y = min[1] <= wy0 && max[1] >= wy1;

            for bz in bz0..=bz1 {
                let wz0 = bz as i64 * BRICK_SIZE_I64;
                let wz1 = wz0 + BRICK_SIZE_I64 - 1;
                let full_z = min[2] <= wz0 && max[2] >= wz1;

                for bx in bx0..=bx1 {
                    let wx0 = bx as i64 * BRICK_SIZE_I64;
                    let wx1 = wx0 + BRICK_SIZE_I64 - 1;
                    let full_x = min[0] <= wx0 && max[0] >= wx1;

                    let coord = BrickCoord::new(bx, by, bz);
                    if full_x && full_y && full_z {
                        if block.is_air() {
                            self.bricks.remove(&coord);
                        } else {
                            self.bricks.insert(coord, Brick::new_uniform(block));
                        }
                        continue;
                    }

                    if block.is_air() && !self.bricks.contains_key(&coord) {
                        continue;
                    }
                    let brick = self
                        .bricks
                        .entry(coord)
                        .or_insert_with(|| Brick::new_uniform(BlockId::AIR));

                    let lx0 = (min[0].max(wx0) - wx0) as usize;
                    let lx1 = (max[0].min(wx1) - wx0) as usize;
                    let ly0 = (min[1].max(wy0) - wy0) as usize;
                    let ly1 = (max[1].min(wy1) - wy0) as usize;
                    let lz0 = (min[2].max(wz0) - wz0) as usize;
                    let lz1 = (max[2].min(wz1) - wz0) as usize;

                    for ly in ly0..=ly1 {
                        for lz in lz0..=lz1 {
                            for lx in lx0..=lx1 {
                                brick.set(lx, ly, lz, block);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn compact_all(&mut self) {
        self.bricks.retain(|_, brick| {
            brick.compact();
            !brick.is_uniform_air()
        });
    }

    #[inline]
    pub fn get_brick(&self, coord: BrickCoord) -> Option<&Brick> {
        self.bricks.get(&coord)
    }

    #[inline]
    pub fn bricks(&self) -> impl Iterator<Item = (&BrickCoord, &Brick)> {
        self.bricks.iter()
    }

    #[inline]
    pub fn brick_coords(&self) -> Vec<BrickCoord> {
        self.bricks.keys().copied().collect()
    }

    pub fn stats(&self) -> WorldStats {
        let mut s = WorldStats {
            total_bricks: self.bricks.len(),
            ..Default::default()
        };
        for brick in self.bricks.values() {
            s.brick_ram_bytes += brick.memory_bytes();
            match brick.storage {
                crate::brick::BrickStorage::Uniform(_) => s.uniform_bricks += 1,
                crate::brick::BrickStorage::Paletted { .. } => s.paletted_bricks += 1,
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_coordinates_and_fill_box() {
        let mut w = VoxelWorld::new();
        w.fill_box([-64, -64, -64], [63, 63, 63], BlockId::STONE);
        w.set_block(-10, -20, -30, BlockId::GOLD_TRIM);
        assert_eq!(w.get_block(-10, -20, -30), BlockId::GOLD_TRIM);
        assert_eq!(w.get_block(-64, -64, -64), BlockId::STONE);
        assert_eq!(w.get_block(64, 0, 0), BlockId::AIR);
    }
}
