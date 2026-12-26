//! Built-in Floating Citadel showcase world and distant monoliths.

use crate::world::VoxelWorld;
use aetheris_core::{BlockId, MaterialRegistry};

/// Generate the built-in floating citadel showcase world with distant monoliths
/// to exercise camera-relative coordinates, Reverse-Z depth, greedy meshing, AO,
/// and atmospheric aerial perspective.
pub fn generate_showcase_world() -> (VoxelWorld, MaterialRegistry) {
    let mut registry = MaterialRegistry::new();
    let trunk = registry.register_mc_state("minecraft:spruce_log[axis=y]");
    let flowers = [
        "minecraft:poppy",
        "minecraft:oxeye_daisy",
        "minecraft:cornflower",
        "minecraft:dandelion",
        "minecraft:pink_tulip",
    ]
    .map(|state| registry.register_mc_state(state));
    let mut world = VoxelWorld::new();

    // 1. Main Floating Island Base (Y = -44 .. 0, radius ~68 at rim)
    for y in -44..=0_i64 {
        let t = (y + 44) as f64 / 44.0;
        let max_r = 6.0 + 62.0 * t.powf(0.68);
        let r_ceil = max_r.ceil() as i64;
        for z in -r_ceil..=r_ceil {
            for x in -r_ceil..=r_ceil {
                let xf = x as f64;
                let zf = z as f64;
                let d = (xf * xf + zf * zf).sqrt();
                // 8 radial buttress ribs under the disk
                let angle = zf.atan2(xf);
                let rib =
                    (angle * 8.0).cos().max(0.0) * 5.5 * (1.0 - (t - 0.5).abs() * 1.4).max(0.0);
                if d <= max_r + rib {
                    let block = if y == 0 {
                        if d > max_r - 3.5 {
                            BlockId::CASTLE_BRICK
                        } else {
                            BlockId::GRASS
                        }
                    } else if y >= -2 {
                        BlockId::DIRT
                    } else if d > max_r - 2.0 && ((x + y + z).abs() % 7 == 0) {
                        BlockId::MOSSY_STONE
                    } else {
                        BlockId::STONE
                    };
                    world.set_block(x, y, z, block);
                }
            }
        }
    }

    // 2. Perimeter Battlement Rim + Gold Trim
    for angle_i in 0..360 {
        let a = (angle_i as f64).to_radians();
        let x = (a.cos() * 66.5).round() as i64;
        let z = (a.sin() * 66.5).round() as i64;
        world.fill_box([x - 1, 1, z - 1], [x + 1, 2, z + 1], BlockId::CASTLE_BRICK);
        if angle_i % 6 == 0 {
            world.set_block(x, 3, z, BlockId::CARVED_MARBLE);
        }
        if angle_i % 18 == 0 {
            world.set_block(x, 4, z, BlockId::LANTERN_WARM);
        }
    }

    // 3. Central Marble Promenade Axes & Reflecting Water Basin (South Plaza)
    world.fill_box([-6, 0, -56], [6, 0, 56], BlockId::CARVED_MARBLE);
    world.fill_box([-56, 0, -6], [56, 0, 6], BlockId::CARVED_MARBLE);
    world.fill_box([-24, 0, -24], [24, 0, 24], BlockId::CARVED_MARBLE);

    // Reflecting pool on south-east / south courtyard (z = 22..44, x = -14..14)
    world.fill_box([-15, -3, 21], [15, 0, 45], BlockId::CARVED_MARBLE);
    world.fill_box([-13, -2, 23], [13, -1, 43], BlockId::WATER);
    world.fill_box([-13, 0, 23], [13, 0, 43], BlockId::AIR);
    // Low marble coping around the pool
    world.fill_box([-14, 1, 22], [14, 1, 22], BlockId::CARVED_MARBLE);
    world.fill_box([-14, 1, 44], [14, 1, 44], BlockId::CARVED_MARBLE);
    world.fill_box([-14, 1, 22], [-14, 1, 44], BlockId::CARVED_MARBLE);
    world.fill_box([14, 1, 22], [14, 1, 44], BlockId::CARVED_MARBLE);

    // 4. Grand Arched Colonnade Pavilion (hollow interior, walkable floor, vaulted stone/slate roof)
    // Placed as a monumental ring & south/west colonnade gallery at r = 28..42
    for &(cx, cz) in &[
        (-34, -20),
        (-34, -8),
        (-34, 4),
        (-34, 16),
        (-34, 28),
        (-22, 28),
        (-22, 16),
        (-22, 4),
        (-22, -8),
        (-22, -20),
    ] {
        // Marble pillar shaft
        world.fill_box(
            [cx - 1, 1, cz - 1],
            [cx + 1, 13, cz + 1],
            BlockId::CARVED_MARBLE,
        );
        world.fill_box(
            [cx - 1, 1, cz - 1],
            [cx + 1, 2, cz + 1],
            BlockId::CASTLE_BRICK,
        );
        world.set_block(cx, 13, cz, BlockId::GOLD_TRIM);
        // Warm lantern bracket facing inward
        let lx = if cx < -28 { cx + 2 } else { cx - 2 };
        world.set_block(lx, 7, cz, BlockId::LANTERN_WARM);
    }
    // Colonnade floor, arch spandrels, and shaded coffered ceiling (Y = 14..17)
    world.fill_box([-36, 0, -24], [-20, 0, 32], BlockId::CARVED_MARBLE);
    world.fill_box([-37, 14, -24], [-19, 15, 32], BlockId::CASTLE_BRICK);
    world.fill_box([-38, 16, -25], [-18, 17, 33], BlockId::DARK_SLATE_ROOF);
    // Arch openings along the inner and outer walls between pillars
    for z in -20..=28_i64 {
        let local = (z + 20).rem_euclid(12);
        if (3..=9).contains(&local) {
            let arch_drop = match local {
                3 | 9 => 2,
                4 | 8 => 1,
                _ => 0,
            };
            if arch_drop > 0 {
                world.fill_box(
                    [-23, 14 - arch_drop, z],
                    [-21, 13, z],
                    BlockId::CARVED_MARBLE,
                );
                world.fill_box(
                    [-35, 14 - arch_drop, z],
                    [-33, 13, z],
                    BlockId::CARVED_MARBLE,
                );
            }
        }
    }

    // Timber & slate gallery pavilion on the east side
    world.fill_box([24, 0, -20], [42, 0, 20], BlockId::TIMBER_PLANK);
    for &z in &[-18_i64, -6, 6, 18] {
        world.fill_box([25, 1, z - 1], [27, 11, z + 1], BlockId::CASTLE_BRICK);
        world.fill_box([39, 1, z - 1], [41, 11, z + 1], BlockId::CASTLE_BRICK);
        world.set_block(28, 6, z, BlockId::LANTERN_WARM);
    }
    world.fill_box([23, 12, -21], [43, 13, 21], BlockId::DARK_SLATE_ROOF);
    world.fill_box([25, 14, -19], [41, 15, 19], BlockId::DARK_SLATE_ROOF);

    // 5. Central Stepped Citadel Spire (Y = 1 .. 110)
    // Tier 1 Base Hall (r = 16, Y = 1..26) with tall arched gateways
    for y in 1..=26_i64 {
        for z in -16..=16_i64 {
            for x in -16..=16_i64 {
                let cheb = x.abs().max(z.abs());
                let oct = x.abs() + z.abs();
                if cheb <= 16 && oct <= 24 && (cheb >= 13 || oct >= 21 || y >= 24) {
                    let is_door = (x.abs() <= 4 && z.abs() >= 13 && y <= 12)
                        || (z.abs() <= 4 && x.abs() >= 13 && y <= 12);
                    if !is_door {
                        let mat = if y % 8 == 0 {
                            BlockId::GOLD_TRIM
                        } else if (x.abs() == 16 || z.abs() == 16)
                            && y > 14
                            && y < 22
                            && (x + z).abs() % 4 == 0
                        {
                            BlockId::GLASS
                        } else {
                            BlockId::CASTLE_BRICK
                        };
                        world.set_block(x, y, z, mat);
                    }
                }
            }
        }
    }
    // Interior glowing altar core
    world.fill_box([-3, 1, -3], [3, 4, 3], BlockId::OBSIDIAN_TRIM);
    world.fill_box([-1, 5, -1], [1, 16, 1], BlockId::CRYSTAL_CYAN);

    // Tier 2 Middle Spire (Y = 27..64, radius 11 -> 8)
    for y in 27..=64_i64 {
        let r = if y < 46 { 11_i64 } else { 8_i64 };
        for z in -r..=r {
            for x in -r..=r {
                let cheb = x.abs().max(z.abs());
                let oct = x.abs() + z.abs();
                if cheb <= r && oct <= (r * 3) / 2 && (cheb >= r - 2 || y == 45 || y == 64) {
                    let mat = if y == 27 || y == 46 || y == 64 {
                        BlockId::GOLD_TRIM
                    } else if (x == 0 || z == 0) && y % 6 >= 2 && y % 6 <= 4 {
                        BlockId::CRYSTAL_CYAN
                    } else if cheb == r {
                        BlockId::CARVED_MARBLE
                    } else {
                        BlockId::CASTLE_BRICK
                    };
                    world.set_block(x, y, z, mat);
                }
            }
        }
    }

    // Tier 3 Slate Crown & Crystal Needle (Y = 65..112)
    for y in 65..=112_i64 {
        let t = (y - 65) as f64 / 47.0;
        let r = ((1.0 - t) * 7.5).round() as i64;
        for z in -r..=r {
            for x in -r..=r {
                if x * x + z * z <= r * r + 1 {
                    let mat = if y >= 94 {
                        BlockId::CRYSTAL_CYAN
                    } else if y % 9 == 0 {
                        BlockId::GOLD_TRIM
                    } else {
                        BlockId::DARK_SLATE_ROOF
                    };
                    world.set_block(x, y, z, mat);
                }
            }
        }
    }

    // 6. Four Cardinal Watchtowers
    for &(tx, tz) in &[(52_i64, 0_i64), (-52, 0), (0, 52), (0, -52)] {
        world.fill_box(
            [tx - 5, 1, tz - 5],
            [tx + 5, 32, tz + 5],
            BlockId::CASTLE_BRICK,
        );
        world.fill_box([tx - 3, 2, tz - 3], [tx + 3, 30, tz + 3], BlockId::AIR);
        // Open the axial passages, with narrow illuminated lancets on each face.
        if tx != 0 {
            world.fill_box([tx - 5, 1, -4], [tx + 5, 9, 4], BlockId::AIR);
        } else {
            world.fill_box([-3, 1, tz - 5], [3, 9, tz + 5], BlockId::AIR);
        }
        for side in [-1, 1] {
            for corner in [-1, 1] {
                let (x, z) = (tx + side * 5, tz + corner * 5);
                world.fill_box([x, 1, z], [x, 33, z], BlockId::CARVED_MARBLE);
            }
            for h in [12, 22] {
                for offset in [-2, 2] {
                    for (x, z) in [(tx + side * 5, tz + offset), (tx + offset, tz + side * 5)] {
                        world.fill_box([x, h, z], [x, h + 5, z], BlockId::OBSIDIAN_TRIM);
                        world.set_block(x, h + 1, z, BlockId::LANTERN_WARM);
                        world.set_block(x, h - 1, z, BlockId::GOLD_TRIM);
                    }
                }
            }
            for h in [10, 20, 30] {
                world.fill_box(
                    [tx - 5, h, tz + side * 5],
                    [tx + 5, h, tz + side * 5],
                    BlockId::CARVED_MARBLE,
                );
                world.fill_box(
                    [tx + side * 5, h, tz - 5],
                    [tx + side * 5, h, tz + 5],
                    BlockId::CARVED_MARBLE,
                );
            }
        }
        for h in 0..14 {
            let radius = 7 - h / 2;
            let mat = if h % 6 == 0 {
                BlockId::GOLD_TRIM
            } else {
                BlockId::DARK_SLATE_ROOF
            };
            world.fill_box(
                [tx - radius, 33 + h, tz - radius],
                [tx + radius, 33 + h, tz + radius],
                mat,
            );
        }
        world.fill_box([tx, 47, tz], [tx, 49, tz], BlockId::CRYSTAL_CYAN);
    }

    build_gardens(&mut world, trunk, &flowers);
    for side in [-1, 1] {
        build_aqueduct(&mut world, side, trunk, &flowers);
    }

    // 7. Distant Multi-Kilometer Floating Megastructure Monoliths (for Reverse-Z & Aerial Perspective!)
    build_distant_monolith(&mut world, 260, 40, -360, 26, 90);
    build_distant_monolith(&mut world, -480, 90, -760, 38, 150);
    build_distant_monolith(&mut world, 680, 150, -1650, 54, 210);
    build_distant_monolith(&mut world, -920, 230, -3050, 72, 280);

    world.compact_all();
    (world, registry)
}

fn cypress(world: &mut VoxelWorld, x: i64, y: i64, z: i64, trunk: BlockId) {
    let height = 10 + (x * 17 + z * 31).rem_euclid(7);
    world.fill_box([x, y, z], [x, y + height - 2, z], trunk);
    for h in 3..=height {
        let r = ((height - h) * 3 / height).min(h - 2);
        for dx in -r..=r {
            for dz in -r..=r {
                if dx * dx + dz * dz <= r * r + 1 {
                    world.set_block(x + dx, y + h, z + dz, BlockId::LEAVES);
                }
            }
        }
    }
}

fn plant_row(world: &mut VoxelWorld, flowers: &[BlockId], x: i64, y: i64, start: i64, end: i64) {
    for z in start..=end {
        if world.get_block(x, y, z).is_air() && world.get_block(x, y - 1, z) == BlockId::GRASS {
            let group = (x.abs() + z.div_euclid(3)).rem_euclid(flowers.len() as i64);
            world.set_block(x, y, z, flowers[group as usize]);
        }
    }
}

fn build_gardens(world: &mut VoxelWorld, trunk: BlockId, flowers: &[BlockId]) {
    use BlockId as B;
    for side in [-1, 1] {
        for z in [-38, 40] {
            for x in [25, 33, 41] {
                let x = x * side;
                world.fill_box([x - 4, 0, z - 7], [x + 4, 2, z + 7], B::CASTLE_BRICK);
                world.fill_box([x - 3, 3, z - 6], [x + 3, 3, z + 6], B::GRASS);
                for dz in [-4, 4] {
                    cypress(world, x, 4, z + dz, trunk);
                }
                for dx in [-3, -2, 2, 3] {
                    plant_row(world, flowers, x + dx, 4, z - 6, z + 6);
                }
            }
        }
        for z in [-42, -30, -18, 18, 30, 42] {
            cypress(world, side * 18, 1, z, trunk);
            if z.abs() <= 30 {
                cypress(world, side * 49, 1, z, trunk);
            }
        }
        plant_row(world, flowers, side * 16, 1, 25, 43);
        for z in [24, 30, 36, 42] {
            let x = side * 14;
            world.fill_box([x, 2, z], [x, 3, z], B::OBSIDIAN_TRIM);
            world.set_block(x, 4, z, B::LANTERN_WARM);
        }
        // Gold-edged pitched roofs over the two galleries.
        let (x, y, front, back) = if side < 0 {
            (-28, 18, -25, 33)
        } else {
            (33, 16, -21, 21)
        };
        world.fill_box([x, y, front], [x, y + 5, back], B::DARK_SLATE_ROOF);
        for tier in 0..=9 {
            for edge in [-1, 1] {
                let e = x + edge * (10 - tier);
                let material = if tier == 0 {
                    B::GOLD_TRIM
                } else {
                    B::DARK_SLATE_ROOF
                };
                world.fill_box(
                    [e, y + tier / 2, front],
                    [e, y + tier / 2 + 1, back],
                    material,
                );
            }
        }
    }
}

fn build_aqueduct(world: &mut VoxelWorld, side: i64, trunk: BlockId, flowers: &[BlockId]) {
    use BlockId as B;
    let cx = side * 135;
    for depth in 0..=42 {
        let radius = 30 - depth * 2 / 3;
        for dz in -radius..=radius {
            let dx = ((radius * radius - dz * dz) as f64).sqrt() as i64;
            let mat = match depth {
                0 => B::GRASS,
                1 | 4 => B::CARVED_MARBLE,
                2 => B::GOLD_TRIM,
                _ => B::STONE,
            };
            world.fill_box([cx - dx, -depth, dz], [cx + dx, -depth, dz], mat);
        }
    }
    // Five spans carry the canal and two footpaths out to the gardens.
    for i in 0..=60 {
        let x = side * (58 + i);
        let offset = (i % 12 - 6).abs();
        let depth = match offset {
            6 => 26,
            5 => 18,
            4 => 10,
            3 => 7,
            _ => 5,
        };
        world.fill_box([x, -depth, -5], [x, 0, 5], B::CASTLE_BRICK);
        world.fill_box([x, 1, -4], [x, 4, 4], B::AIR);
        world.fill_box([x, 0, -2], [x, 0, 2], B::WATER);
        for z in [-5, 5] {
            world.set_block(x, 1, z, B::CARVED_MARBLE);
            world.set_block(x, -2, z, B::GOLD_TRIM);
            if offset == 6 {
                world.set_block(x, 2, z, B::LANTERN_WARM);
            }
        }
    }
    for z in [-19, 19] {
        for dx in [-14, -7, 0, 7, 14] {
            cypress(world, cx + dx, 1, z, trunk);
        }
        for dx in -15_i64..=15 {
            if dx.abs() > 5 {
                let border = z.signum() * 14;
                plant_row(world, flowers, cx + dx, 1, border - 1, border + 1);
            }
        }
    }
    world.fill_box([cx - 17, 0, -11], [cx + 17, 0, 11], B::CARVED_MARBLE);
    world.fill_box([cx - 17, 0, -2], [cx + 17, 0, 2], B::WATER);
    world.fill_box([cx - 15, 0, -9], [cx + 15, 0, 9], B::WATER);
    world.fill_box([cx - 3, 0, 9], [cx + 3, 0, 30], B::WATER);
    // A spillway drops into a lower marble cistern rather than ending in midair.
    for tier in 0..=2 {
        let z = 30 + tier * 4;
        let y = -8 * tier;
        world.fill_box([cx - 3, y - 8, z], [cx + 3, y, z], B::WATER);
        world.fill_box([cx - 3, y - 8, z], [cx + 3, y - 8, z + 4], B::WATER);
        world.fill_box(
            [cx - 5, y - 10, z - 25],
            [cx + 5, y - 9, z + 5],
            B::CARVED_MARBLE,
        );
        for dx in [-4, 4] {
            world.fill_box([cx + dx, y - 8, z], [cx + dx, y - 8, z + 4], B::GOLD_TRIM);
        }
    }
    world.fill_box([cx - 8, -27, 34], [cx + 8, -25, 46], B::CASTLE_BRICK);
    world.fill_box([cx - 8, -24, 36], [cx + 8, -24, 46], B::CARVED_MARBLE);
    world.fill_box([cx - 6, -24, 38], [cx + 6, -24, 44], B::WATER);
    // Freestanding stepped arch above a suspended crystal.
    let top = if side < 0 { 42 } else { 30 };
    for edge in [-1, 1] {
        for h in 1..=top {
            let x = cx + edge * (12 - (h - top + 12).max(0));
            let mat = if h % 9 == 0 {
                B::GOLD_TRIM
            } else {
                B::CARVED_MARBLE
            };
            world.fill_box([x - 2, h, -2], [x + 2, h, 2], mat);
        }
    }
    for h in -7_i64..=7 {
        let r = (7 - h.abs()) / 2;
        world.fill_box(
            [cx - r, top - 16 + h, -r],
            [cx + r, top - 16 + h, r],
            B::CRYSTAL_CYAN,
        );
    }
}

fn build_distant_monolith(
    world: &mut VoxelWorld,
    cx: i64,
    cy: i64,
    cz: i64,
    radius: i64,
    height: i64,
) {
    // Tapered floating rock underside (boxy-stepped so uniform bricks compress cleanly!)
    let root_steps = 4;
    for s in 0..root_steps {
        let r = (radius * (root_steps - s)) / (root_steps + 1);
        let y0 = cy - (s + 1) * (height / 8);
        let y1 = cy - s * (height / 8) - 1;
        world.fill_box([cx - r, y0, cz - r], [cx + r, y1, cz + r], BlockId::STONE);
    }
    // Citadel deck & tiered tower
    world.fill_box(
        [cx - radius, cy, cz - radius],
        [cx + radius, cy + 4, cz + radius],
        BlockId::CASTLE_BRICK,
    );
    let r2 = (radius * 2) / 3;
    world.fill_box(
        [cx - r2, cy + 5, cz - r2],
        [cx + r2, cy + height / 2, cz + r2],
        BlockId::CARVED_MARBLE,
    );
    let r3 = radius / 3;
    world.fill_box(
        [cx - r3, cy + height / 2 + 1, cz - r3],
        [cx + r3, cy + (height * 4) / 5, cz + r3],
        BlockId::DARK_SLATE_ROOF,
    );
    let r4 = (radius / 7).max(2);
    world.fill_box(
        [cx - r4, cy + (height * 4) / 5 + 1, cz - r4],
        [cx + r4, cy + height, cz + r4],
        BlockId::CRYSTAL_CYAN,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn showcase_builds_compactly_within_ram_budget() {
        let (w, registry) = generate_showcase_world();
        assert_eq!(registry.get(w.get_block(18, 1, 30)).name, "spruce_log");
        assert_eq!(
            registry.get(w.get_block(16, 1, 30)).shape,
            aetheris_core::BlockShape::Cross
        );
        assert_eq!(w.get_block(31, 0, 10), BlockId::TIMBER_PLANK);
        let stats = w.stats();
        assert_eq!(w.get_block(135, -24, 42), BlockId::WATER);
        assert_eq!(w.get_block(-90, 0, 0), BlockId::WATER);
        assert_eq!(w.get_block(90, 1, 4), BlockId::AIR);
        assert_eq!(w.get_block(90, 0, 4), BlockId::CASTLE_BRICK);
        assert!(stats.total_bricks > 50);
        // Should fit easily under 16 MiB
        assert!(stats.brick_ram_bytes < 16 * 1024 * 1024);
        // Verify distant monolith exists ~3.2 km away
        assert_ne!(w.get_block(-920, 232, -3050), BlockId::AIR);
    }
}
