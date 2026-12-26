//! Greedy voxel mesher with 4-corner smooth ambient occlusion, diagonal flip,
//! 16-byte sub-voxel quantized vertices (`1/16` block increments), LOD0 non-cubic
//! block shapes, and verified CCW winding across all 6 face directions.

use aetheris_core::{BRICK_SIZE, BlockId, BlockShape, BrickCoord, MaterialRegistry};
use aetheris_world::{Brick, BrickStorage, VoxelWorld};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VoxelVertex {
    /// `x_q16: u16 | ((y_q16: u16) << 16)` (`0..=512` = `0.0..=32.0` in `1/16` block increments).
    pub pos_xy: u32,
    /// `z_q16: u16 | ((normal_id & 7) << 16) | ((ao & 3) << 19)`.
    pub pos_z_norm_ao: u32,
    /// `u_q16: u16 | ((v_q16: u16) << 16)`.
    pub packed_uv: u32,
    pub material_id: u32,
}

impl VoxelVertex {
    #[inline]
    pub fn pack_q16(
        pos_q16: [u16; 3],
        normal_id: u32,
        ao: u32,
        uv_q16: [u16; 2],
        material_id: u32,
    ) -> Self {
        debug_assert!(pos_q16[0] <= 512 && pos_q16[1] <= 512 && pos_q16[2] <= 512);
        debug_assert!(normal_id < 8 && ao <= 3);
        let pos_xy = (pos_q16[0] as u32) | ((pos_q16[1] as u32) << 16);
        let pos_z_norm_ao = (pos_q16[2] as u32) | ((normal_id & 7) << 16) | ((ao & 3) << 19);
        let packed_uv = (uv_q16[0] as u32) | ((uv_q16[1] as u32) << 16);
        Self {
            pos_xy,
            pos_z_norm_ao,
            packed_uv,
            material_id,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BrickMesh {
    pub coord: BrickCoord,
    pub lod: u8,
    pub vertices: Vec<VoxelVertex>,
    pub indices: Vec<u32>,
    pub water_indices: Vec<u32>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct CellMask {
    block: BlockId,
    ao00: u8,
    ao10: u8,
    ao11: u8,
    ao01: u8,
}

/// Face specification: `(normal_id, d_axis, u_axis, v_axis, sign, flip_winding)`.
/// `u_axis` maps to horizontal texture U, `v_axis` maps to vertical texture V.
struct FaceSpec {
    normal_id: u32,
    d_axis: usize,
    u_axis: usize,
    v_axis: usize,
    sign: i32,
    /// True if `u_dir x v_dir` is opposite to `normal` so winding must be `(00, 01, 11, 10)`.
    flip_winding: bool,
}

const FACES: [FaceSpec; 6] = [
    // 0: +X, u=+Z, v=+Y -> (+Z) x (+Y) = -X (flip)
    FaceSpec {
        normal_id: 0,
        d_axis: 0,
        u_axis: 2,
        v_axis: 1,
        sign: 1,
        flip_winding: true,
    },
    // 1: -X, u=+Z, v=+Y -> (+Z) x (+Y) = -X (matches)
    FaceSpec {
        normal_id: 1,
        d_axis: 0,
        u_axis: 2,
        v_axis: 1,
        sign: -1,
        flip_winding: false,
    },
    // 2: +Y, u=+Z, v=+X -> (+Z) x (+X) = +Y (matches)
    FaceSpec {
        normal_id: 2,
        d_axis: 1,
        u_axis: 2,
        v_axis: 0,
        sign: 1,
        flip_winding: false,
    },
    // 3: -Y, u=+Z, v=+X -> (+Z) x (+X) = +Y (flip)
    FaceSpec {
        normal_id: 3,
        d_axis: 1,
        u_axis: 2,
        v_axis: 0,
        sign: -1,
        flip_winding: true,
    },
    // 4: +Z, u=+X, v=+Y -> (+X) x (+Y) = +Z (matches)
    FaceSpec {
        normal_id: 4,
        d_axis: 2,
        u_axis: 0,
        v_axis: 1,
        sign: 1,
        flip_winding: false,
    },
    // 5: -Z, u=+X, v=+Y -> (+X) x (+Y) = +Z (flip)
    FaceSpec {
        normal_id: 5,
        d_axis: 2,
        u_axis: 0,
        v_axis: 1,
        sign: -1,
        flip_winding: true,
    },
];

struct MeshBuilder {
    vertices: Vec<VoxelVertex>,
    indices: Vec<u32>,
    water_indices: Vec<u32>,
    aabb_min_q16: [u16; 3],
    aabb_max_q16: [u16; 3],
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            water_indices: Vec::new(),
            aabb_min_q16: [u16::MAX; 3],
            aabb_max_q16: [0; 3],
        }
    }

    #[inline]
    fn push_vertex(
        &mut self,
        pos_q16: [u16; 3],
        normal_id: u32,
        ao: u32,
        uv_q16: [u16; 2],
        material_id: u32,
    ) {
        for (i, &q) in pos_q16.iter().enumerate() {
            self.aabb_min_q16[i] = self.aabb_min_q16[i].min(q);
            self.aabb_max_q16[i] = self.aabb_max_q16[i].max(q);
        }
        self.vertices.push(VoxelVertex::pack_q16(
            pos_q16,
            normal_id,
            ao,
            uv_q16,
            material_id,
        ));
    }

    fn finish(self, coord: BrickCoord, lod: u8) -> BrickMesh {
        let (aabb_min, aabb_max) = if self.vertices.is_empty() {
            ([0.0; 3], [0.0; 3])
        } else {
            (
                [
                    self.aabb_min_q16[0] as f32 / 16.0,
                    self.aabb_min_q16[1] as f32 / 16.0,
                    self.aabb_min_q16[2] as f32 / 16.0,
                ],
                [
                    self.aabb_max_q16[0] as f32 / 16.0,
                    self.aabb_max_q16[1] as f32 / 16.0,
                    self.aabb_max_q16[2] as f32 / 16.0,
                ],
            )
        };
        BrickMesh {
            coord,
            lod,
            vertices: self.vertices,
            indices: self.indices,
            water_indices: self.water_indices,
            aabb_min,
            aabb_max,
        }
    }
}

/// Sample a voxel in brick-local coordinates `0..32`, or up to 1 brick outside along a single axis.
/// Returns `BlockId::AIR` if the neighbor brick is `None` or on multi-axis boundary diagonals.
#[inline]
pub fn sample_voxel(
    brick: &Brick,
    neighbors: &[Option<&Brick>; 6],
    lx: i32,
    ly: i32,
    lz: i32,
) -> BlockId {
    let size = BRICK_SIZE as i32;
    let in_x = (0..size).contains(&lx);
    let in_y = (0..size).contains(&ly);
    let in_z = (0..size).contains(&lz);
    if in_x && in_y && in_z {
        return brick.get(lx as usize, ly as usize, lz as usize);
    }
    if !in_x && in_y && in_z {
        if lx >= size && lx < size * 2 {
            return neighbors[0].map_or(BlockId::AIR, |b| {
                b.get((lx - size) as usize, ly as usize, lz as usize)
            });
        }
        if lx < 0 && lx >= -size {
            return neighbors[1].map_or(BlockId::AIR, |b| {
                b.get((lx + size) as usize, ly as usize, lz as usize)
            });
        }
    } else if in_x && !in_y && in_z {
        if ly >= size && ly < size * 2 {
            return neighbors[2].map_or(BlockId::AIR, |b| {
                b.get(lx as usize, (ly - size) as usize, lz as usize)
            });
        }
        if ly < 0 && ly >= -size {
            return neighbors[3].map_or(BlockId::AIR, |b| {
                b.get(lx as usize, (ly + size) as usize, lz as usize)
            });
        }
    } else if in_x && in_y && !in_z {
        if lz >= size && lz < size * 2 {
            return neighbors[4].map_or(BlockId::AIR, |b| {
                b.get(lx as usize, ly as usize, (lz - size) as usize)
            });
        }
        if lz < 0 && lz >= -size {
            return neighbors[5].map_or(BlockId::AIR, |b| {
                b.get(lx as usize, ly as usize, (lz + size) as usize)
            });
        }
    }
    BlockId::AIR
}

#[inline]
fn is_face_visible(cur: BlockId, neighbor: BlockId, registry: &MaterialRegistry) -> bool {
    if cur.is_air() {
        return false;
    }
    if neighbor.is_air() {
        return true;
    }
    let m_cur = registry.get(cur);
    let m_nbr = registry.get(neighbor);
    if m_cur.is_water {
        return !m_nbr.is_opaque && !m_nbr.is_water;
    }
    if !m_cur.is_opaque {
        return !m_nbr.is_opaque && cur != neighbor;
    }
    !m_nbr.is_opaque
}

#[inline]
fn is_occluder(
    brick: &Brick,
    neighbors: &[Option<&Brick>; 6],
    lx: i32,
    ly: i32,
    lz: i32,
    registry: &MaterialRegistry,
) -> bool {
    let b = sample_voxel(brick, neighbors, lx, ly, lz);
    !b.is_air() && registry.get(b).is_opaque
}

#[inline]
fn corner_ao(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u8 + side2 as u8 + corner as u8)
    }
}

/// Emit an axis-aligned sub-voxel box (`box_min..box_max` in `0..=16` local units)
/// with strict CCW winding on all 6 faces matching `FACES`.
fn emit_box_q16(
    builder: &mut MeshBuilder,
    voxel_origin_q16: [u16; 3],
    box_min: [u16; 3],
    box_max: [u16; 3],
    material_id: u32,
) {
    if box_min[0] >= box_max[0] || box_min[1] >= box_max[1] || box_min[2] >= box_max[2] {
        return;
    }
    let min_q = [
        voxel_origin_q16[0] + box_min[0],
        voxel_origin_q16[1] + box_min[1],
        voxel_origin_q16[2] + box_min[2],
    ];
    let max_q = [
        voxel_origin_q16[0] + box_max[0],
        voxel_origin_q16[1] + box_max[1],
        voxel_origin_q16[2] + box_max[2],
    ];

    for spec in &FACES {
        let d_val = if spec.sign > 0 {
            max_q[spec.d_axis]
        } else {
            min_q[spec.d_axis]
        };
        let u0 = min_q[spec.u_axis];
        let u1 = max_q[spec.u_axis];
        let v0 = min_q[spec.v_axis];
        let v1 = max_q[spec.v_axis];
        let uv_u0 = box_min[spec.u_axis];
        let uv_u1 = box_max[spec.u_axis];
        let uv_v0 = box_min[spec.v_axis];
        let uv_v1 = box_max[spec.v_axis];

        let make_pos = |pu: u16, pv: u16| -> [u16; 3] {
            let mut p = [0u16; 3];
            p[spec.d_axis] = d_val;
            p[spec.u_axis] = pu;
            p[spec.v_axis] = pv;
            p
        };

        let c00 = (make_pos(u0, v0), [uv_u0, uv_v0]);
        let c10 = (make_pos(u1, v0), [uv_u1, uv_v0]);
        let c11 = (make_pos(u1, v1), [uv_u1, uv_v1]);
        let c01 = (make_pos(u0, v1), [uv_u0, uv_v1]);

        let ordered = if spec.flip_winding {
            [c00, c01, c11, c10]
        } else {
            [c00, c10, c11, c01]
        };

        let base = builder.vertices.len() as u32;
        for (pos, uv) in ordered {
            builder.push_vertex(pos, spec.normal_id, 3, uv, material_id);
        }
        builder
            .indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn emit_non_cubic_shape(
    builder: &mut MeshBuilder,
    voxel_origin_q16: [u16; 3],
    shape: BlockShape,
    material_id: u32,
) {
    match shape {
        BlockShape::FullCube => {}
        BlockShape::Slab { top } => {
            if top {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [0, 8, 0],
                    [16, 16, 16],
                    material_id,
                );
            } else {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [0, 0, 0],
                    [16, 8, 16],
                    material_id,
                );
            }
        }
        BlockShape::Stair { facing, top } => {
            // Full-width base slab
            let (base_y0, base_y1, riser_y0, riser_y1) =
                if top { (8, 16, 0, 8) } else { (0, 8, 8, 16) };
            emit_box_q16(
                builder,
                voxel_origin_q16,
                [0, base_y0, 0],
                [16, base_y1, 16],
                material_id,
            );
            // Oriented half-step riser: 0 = North (-Z), 1 = South (+Z), 2 = East (+X), 3 = West (-X)
            let (rx0, rz0, rx1, rz1) = match facing & 3 {
                0 => (0, 0, 16, 8),
                1 => (0, 8, 16, 16),
                2 => (8, 0, 16, 16),
                _ => (0, 0, 8, 16),
            };
            emit_box_q16(
                builder,
                voxel_origin_q16,
                [rx0, riser_y0, rz0],
                [rx1, riser_y1, rz1],
                material_id,
            );
        }
        BlockShape::WallOrFence { mask } => {
            let has_post = (mask & 16) != 0 || (mask & 15) == 0;
            let (c_min, c_max, post_h) = if has_post {
                (5u16, 11u16, 16u16)
            } else {
                (6u16, 10u16, 14u16)
            };
            emit_box_q16(
                builder,
                voxel_origin_q16,
                [c_min, 0, c_min],
                [c_max, post_h, c_max],
                material_id,
            );
            // North (-Z)
            if (mask & 1) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [6, 0, 0],
                    [10, 14, c_min],
                    material_id,
                );
            }
            // South (+Z)
            if (mask & 2) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [6, 0, c_max],
                    [10, 14, 16],
                    material_id,
                );
            }
            // East (+X)
            if (mask & 4) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [c_max, 0, 6],
                    [16, 14, 10],
                    material_id,
                );
            }
            // West (-X)
            if (mask & 8) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [0, 0, 6],
                    [c_min, 14, 10],
                    material_id,
                );
            }
        }
        BlockShape::PaneOrBar { mask } => {
            emit_box_q16(
                builder,
                voxel_origin_q16,
                [7, 0, 7],
                [9, 16, 9],
                material_id,
            );
            if (mask & 1) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [7, 0, 0],
                    [9, 16, 7],
                    material_id,
                );
            }
            if (mask & 2) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [7, 0, 9],
                    [9, 16, 16],
                    material_id,
                );
            }
            if (mask & 4) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [9, 0, 7],
                    [16, 16, 9],
                    material_id,
                );
            }
            if (mask & 8) != 0 {
                emit_box_q16(
                    builder,
                    voxel_origin_q16,
                    [0, 0, 7],
                    [7, 16, 9],
                    material_id,
                );
            }
        }
        BlockShape::Cross => {
            let [x, y, z] = voxel_origin_q16;
            // Normal IDs 6 and 7 identify the two diagonals, not cube faces.
            for (id, a, b) in [(6, 1, 15), (7, 15, 1)] {
                let base = builder.vertices.len() as u32;
                for (p, uv) in [
                    ([x + 1, y, z + a], [0, 16]),
                    ([x + 15, y, z + b], [16, 16]),
                    ([x + 15, y + 16, z + b], [16, 0]),
                    ([x + 1, y + 16, z + a], [0, 0]),
                ] {
                    builder.push_vertex(p, id, 3, uv, material_id);
                }
                for i in [0, 1, 2, 0, 2, 3, 2, 1, 0, 3, 2, 0] {
                    builder.indices.push(base + i);
                }
            }
        }
        BlockShape::SmallDeco => {
            emit_box_q16(
                builder,
                voxel_origin_q16,
                [4, 0, 4],
                [12, 10, 12],
                material_id,
            );
        }
    }
}

/// Generate a greedy-meshed `BrickMesh` using direct neighbor brick references
/// (parallelizable without locking `VoxelWorld`).
///
/// `neighbors` order matches `normal_id`: `[+X, -X, +Y, -Y, +Z, -Z]`.
pub fn mesh_brick_with_neighbors(
    brick: &Brick,
    neighbors: [Option<&Brick>; 6],
    coord: BrickCoord,
    lod: u8,
    registry: &MaterialRegistry,
) -> BrickMesh {
    if brick.is_uniform_air() {
        return BrickMesh {
            coord,
            lod,
            ..Default::default()
        };
    }

    let mut builder = MeshBuilder::new();
    let has_full_cube = match &brick.storage {
        BrickStorage::Uniform(b) => !b.is_air() && registry.get(*b).shape == BlockShape::FullCube,
        BrickStorage::Paletted { palette, .. } => palette
            .iter()
            .any(|&b| !b.is_air() && registry.get(b).shape == BlockShape::FullCube),
    };

    if has_full_cube {
        let mut mask: [Option<CellMask>; BRICK_SIZE * BRICK_SIZE] = [None; BRICK_SIZE * BRICK_SIZE];

        for spec in &FACES {
            for d in 0..BRICK_SIZE {
                mask.fill(None);
                let mut any_visible = false;

                for v in 0..BRICK_SIZE {
                    for u in 0..BRICK_SIZE {
                        let mut l = [0usize; 3];
                        l[spec.d_axis] = d;
                        l[spec.u_axis] = u;
                        l[spec.v_axis] = v;

                        let cur = brick.get(l[0], l[1], l[2]);
                        if cur.is_air() || registry.get(cur).shape != BlockShape::FullCube {
                            continue;
                        }

                        let mut nl = [l[0] as i32, l[1] as i32, l[2] as i32];
                        nl[spec.d_axis] += spec.sign;
                        let nbr = sample_voxel(brick, &neighbors, nl[0], nl[1], nl[2]);

                        if !is_face_visible(cur, nbr, registry) {
                            continue;
                        }

                        // Compute smooth AO at the 4 corners on the neighbor plane `nl`
                        let ao_at = |su: i32, sv: i32| -> u8 {
                            let mut p_u = nl;
                            p_u[spec.u_axis] += su;
                            let mut p_v = nl;
                            p_v[spec.v_axis] += sv;
                            let mut p_uv = nl;
                            p_uv[spec.u_axis] += su;
                            p_uv[spec.v_axis] += sv;
                            corner_ao(
                                is_occluder(brick, &neighbors, p_u[0], p_u[1], p_u[2], registry),
                                is_occluder(brick, &neighbors, p_v[0], p_v[1], p_v[2], registry),
                                is_occluder(brick, &neighbors, p_uv[0], p_uv[1], p_uv[2], registry),
                            )
                        };

                        mask[v * BRICK_SIZE + u] = Some(CellMask {
                            block: cur,
                            ao00: ao_at(-1, -1),
                            ao10: ao_at(1, -1),
                            ao11: ao_at(1, 1),
                            ao01: ao_at(-1, 1),
                        });
                        any_visible = true;
                    }
                }

                if !any_visible {
                    continue;
                }

                // Greedy 2D rectangle merge
                for v in 0..BRICK_SIZE {
                    let mut u = 0;
                    while u < BRICK_SIZE {
                        let Some(cell) = mask[v * BRICK_SIZE + u] else {
                            u += 1;
                            continue;
                        };

                        let mut w = 1;
                        while u + w < BRICK_SIZE && mask[v * BRICK_SIZE + u + w] == Some(cell) {
                            w += 1;
                        }

                        let mut h = 1;
                        'height_loop: while v + h < BRICK_SIZE {
                            for k in 0..w {
                                if mask[(v + h) * BRICK_SIZE + u + k] != Some(cell) {
                                    break 'height_loop;
                                }
                            }
                            h += 1;
                        }

                        for dv in 0..h {
                            for du in 0..w {
                                mask[(v + dv) * BRICK_SIZE + u + du] = None;
                            }
                        }

                        let plane_d_q16 = (if spec.sign > 0 { d + 1 } else { d } * 16) as u16;
                        let make_pos_q16 = |pu: usize, pv: usize| -> [u16; 3] {
                            let mut p = [0u16; 3];
                            p[spec.d_axis] = plane_d_q16;
                            p[spec.u_axis] = (pu * 16) as u16;
                            p[spec.v_axis] = (pv * 16) as u16;
                            p
                        };

                        let mat_id = cell.block.0 as u32;
                        let base_vtx = builder.vertices.len() as u32;
                        let uw = (w * 16) as u16;
                        let vh = (h * 16) as u16;

                        let p00 = (make_pos_q16(u, v), cell.ao00, [0, 0]);
                        let p10 = (make_pos_q16(u + w, v), cell.ao10, [uw, 0]);
                        let p11 = (make_pos_q16(u + w, v + h), cell.ao11, [uw, vh]);
                        let p01 = (make_pos_q16(u, v + h), cell.ao01, [0, vh]);

                        // Ordered CCW in world space
                        let ordered = if spec.flip_winding {
                            [p00, p01, p11, p10]
                        } else {
                            [p00, p10, p11, p01]
                        };

                        for (pos, ao, uv) in ordered {
                            builder.push_vertex(pos, spec.normal_id, ao as u32, uv, mat_id);
                        }

                        let (a0, a1, a2, a3) =
                            (ordered[0].1, ordered[1].1, ordered[2].1, ordered[3].1);

                        let target_indices = if registry.get(cell.block).is_water {
                            &mut builder.water_indices
                        } else {
                            &mut builder.indices
                        };

                        // Flip quad diagonal to prevent AO interpolation anisotropy
                        if a0 as u16 + a2 as u16 >= a1 as u16 + a3 as u16 {
                            target_indices.extend_from_slice(&[
                                base_vtx,
                                base_vtx + 1,
                                base_vtx + 2,
                                base_vtx,
                                base_vtx + 2,
                                base_vtx + 3,
                            ]);
                        } else {
                            target_indices.extend_from_slice(&[
                                base_vtx + 1,
                                base_vtx + 2,
                                base_vtx + 3,
                                base_vtx + 1,
                                base_vtx + 3,
                                base_vtx,
                            ]);
                        }

                        u += w;
                    }
                }
            }
        }
    }

    // Post-pass at LOD0 for non-cubic Minecraft shapes
    if lod == 0 {
        let has_non_cubic = match &brick.storage {
            BrickStorage::Uniform(b) => {
                !b.is_air() && registry.get(*b).shape != BlockShape::FullCube
            }
            BrickStorage::Paletted { palette, .. } => palette
                .iter()
                .any(|&b| !b.is_air() && registry.get(b).shape != BlockShape::FullCube),
        };
        if has_non_cubic {
            for y in 0..BRICK_SIZE {
                for z in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        let b = brick.get(x, y, z);
                        if b.is_air() {
                            continue;
                        }
                        let shape = registry.get(b).shape;
                        if shape != BlockShape::FullCube {
                            let origin_q16 = [(x * 16) as u16, (y * 16) as u16, (z * 16) as u16];
                            emit_non_cubic_shape(&mut builder, origin_q16, shape, b.0 as u32);
                        }
                    }
                }
            }
        }
    }

    builder.finish(coord, lod)
}

/// Generate a greedy-meshed `BrickMesh` for `coord`, culling against neighbor bricks.
pub fn mesh_brick(world: &VoxelWorld, coord: BrickCoord, registry: &MaterialRegistry) -> BrickMesh {
    let Some(brick) = world.get_brick(coord) else {
        return BrickMesh {
            coord,
            lod: 0,
            ..Default::default()
        };
    };
    let c = coord.0;
    let neighbors = [
        world.get_brick(BrickCoord::new(c.x + 1, c.y, c.z)),
        world.get_brick(BrickCoord::new(c.x - 1, c.y, c.z)),
        world.get_brick(BrickCoord::new(c.x, c.y + 1, c.z)),
        world.get_brick(BrickCoord::new(c.x, c.y - 1, c.z)),
        world.get_brick(BrickCoord::new(c.x, c.y, c.z + 1)),
        world.get_brick(BrickCoord::new(c.x, c.y, c.z - 1)),
    ];
    mesh_brick_with_neighbors(brick, neighbors, coord, 0, registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn unpack_pos(v: &VoxelVertex) -> Vec3 {
        let x = (v.pos_xy & 0xFFFF) as f32 / 16.0;
        let y = ((v.pos_xy >> 16) & 0xFFFF) as f32 / 16.0;
        let z = (v.pos_z_norm_ao & 0xFFFF) as f32 / 16.0;
        Vec3::new(x, y, z)
    }

    fn unpack_normal(v: &VoxelVertex) -> Vec3 {
        let nid = (v.pos_z_norm_ao >> 16) & 7;
        match nid {
            0 => Vec3::X,
            1 => Vec3::NEG_X,
            2 => Vec3::Y,
            3 => Vec3::NEG_Y,
            4 => Vec3::Z,
            5 => Vec3::NEG_Z,
            _ => panic!("invalid normal id: {nid}"),
        }
    }

    fn unpack_ao(v: &VoxelVertex) -> u32 {
        (v.pos_z_norm_ao >> 19) & 3
    }

    fn assert_indices_ccw_winding(vertices: &[VoxelVertex], indices: &[u32]) {
        assert!(!indices.is_empty());
        assert_eq!(indices.len() % 3, 0);
        for tri in indices.as_chunks::<3>().0 {
            let v0 = &vertices[tri[0] as usize];
            let v1 = &vertices[tri[1] as usize];
            let v2 = &vertices[tri[2] as usize];
            let p0 = unpack_pos(v0);
            let p1 = unpack_pos(v1);
            let p2 = unpack_pos(v2);
            let n0 = unpack_normal(v0);
            let n1 = unpack_normal(v1);
            let n2 = unpack_normal(v2);
            assert_eq!(n0, n1);
            assert_eq!(n0, n2);
            let cross = (p1 - p0).cross(p2 - p0);
            assert!(
                cross.dot(n0) > 0.0,
                "Non-CCW triangle detected for normal {n0:?}: p0={p0:?}, p1={p1:?}, p2={p2:?}, cross={cross:?}"
            );
        }
    }

    fn assert_ccw_winding(mesh: &BrickMesh) {
        assert_indices_ccw_winding(&mesh.vertices, &mesh.indices);
    }

    #[test]
    fn voxel_vertex_is_16_bytes() {
        assert_eq!(std::mem::size_of::<VoxelVertex>(), 16);
    }

    #[test]
    fn single_voxel_produces_6_quads_ccw() {
        let reg = MaterialRegistry::new();
        let mut world = VoxelWorld::new();
        world.set_block(5, 5, 5, BlockId::STONE);
        let mesh = mesh_brick(&world, BrickCoord::new(0, 0, 0), &reg);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        assert_ccw_winding(&mesh);
        assert_eq!(mesh.aabb_min, [5.0, 5.0, 5.0]);
        assert_eq!(mesh.aabb_max, [6.0, 6.0, 6.0]);
    }

    #[test]
    fn uniform_slab_merges_greedily_into_6_quads() {
        let reg = MaterialRegistry::new();
        let mut world = VoxelWorld::new();
        world.fill_box([0, 0, 0], [31, 0, 31], BlockId::CASTLE_BRICK);
        let mesh = mesh_brick(&world, BrickCoord::new(0, 0, 0), &reg);
        // 32x32x1 slab merges into 1 top, 1 bottom, 4 side quads = 6 quads = 12 tris!
        assert_eq!(mesh.indices.len(), 36);
        assert_ccw_winding(&mesh);
        assert_eq!(mesh.aabb_min, [0.0, 0.0, 0.0]);
        assert_eq!(mesh.aabb_max, [32.0, 1.0, 32.0]);
    }

    #[test]
    fn concave_corner_darkens_ao_and_flips_cleanly() {
        let reg = MaterialRegistry::new();
        let mut world = VoxelWorld::new();
        world.fill_box([2, 0, 2], [6, 0, 6], BlockId::STONE);
        world.fill_box([2, 1, 2], [2, 3, 2], BlockId::CARVED_MARBLE);
        let mesh = mesh_brick(&world, BrickCoord::new(0, 0, 0), &reg);
        assert_ccw_winding(&mesh);
        let has_darkened_ao = mesh.vertices.iter().any(|v| unpack_ao(v) < 3);
        assert!(has_darkened_ao);
    }

    #[test]
    fn non_cubic_shapes_emit_strict_ccw_and_tight_aabb() {
        let mut reg = MaterialRegistry::new();
        let shapes_mc = [
            "minecraft:oak_slab[type=bottom]",
            "minecraft:oak_slab[type=top]",
            "minecraft:stone_brick_stairs[facing=north,half=bottom]",
            "minecraft:stone_brick_stairs[facing=south,half=bottom]",
            "minecraft:stone_brick_stairs[facing=east,half=bottom]",
            "minecraft:stone_brick_stairs[facing=west,half=top]",
            "minecraft:cobblestone_wall[north=low,south=low,east=none,west=none,up=true]",
            "minecraft:cobblestone_wall[north=low,south=low,east=none,west=none,up=false]",
            "minecraft:iron_bars[north=false,south=false,east=false,west=false]",
            "minecraft:glass_pane[north=true,south=true,east=true,west=false]",
            "minecraft:lantern[hanging=false]",
        ];

        for mc_state in shapes_mc {
            let id = reg.register_mc_state(mc_state);
            let mut brick = Brick::new_uniform(BlockId::AIR);
            brick.set(4, 4, 4, id);
            let mesh =
                mesh_brick_with_neighbors(&brick, [None; 6], BrickCoord::new(0, 0, 0), 0, &reg);
            assert_ccw_winding(&mesh);
            assert!(mesh.aabb_min[0] >= 4.0 && mesh.aabb_max[0] <= 5.0);
            assert!(mesh.aabb_min[1] >= 4.0 && mesh.aabb_max[1] <= 5.0);
            assert!(mesh.aabb_min[2] >= 4.0 && mesh.aabb_max[2] <= 5.0);

            // At lod > 0, non-cubic post-pass is skipped
            let lod1_mesh =
                mesh_brick_with_neighbors(&brick, [None; 6], BrickCoord::new(0, 0, 0), 1, &reg);
            assert!(lod1_mesh.vertices.is_empty());
            assert!(lod1_mesh.indices.is_empty());
        }
    }

    #[test]
    fn neighbor_culling_across_brick_boundary() {
        let reg = MaterialRegistry::new();
        let mut brick = Brick::new_uniform(BlockId::AIR);
        brick.set(31, 10, 10, BlockId::STONE);
        let mut pos_x_nbr = Brick::new_uniform(BlockId::AIR);
        pos_x_nbr.set(0, 10, 10, BlockId::STONE);

        let mesh_unculled =
            mesh_brick_with_neighbors(&brick, [None; 6], BrickCoord::new(0, 0, 0), 0, &reg);
        let mesh_culled = mesh_brick_with_neighbors(
            &brick,
            [Some(&pos_x_nbr), None, None, None, None, None],
            BrickCoord::new(0, 0, 0),
            0,
            &reg,
        );
        assert_eq!(mesh_unculled.indices.len(), 36);
        assert_eq!(mesh_culled.indices.len(), 30);
        assert_ccw_winding(&mesh_culled);
    }

    #[test]
    fn flowers_emit_two_double_sided_diagonals() {
        let mut reg = MaterialRegistry::new();
        let id = reg.register_mc_state("minecraft:poppy");
        let mut world = VoxelWorld::new();
        world.set_block(1, 1, 1, id);
        let mesh = mesh_brick(&world, BrickCoord::new(0, 0, 0), &reg);
        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.indices.len(), 24);
        for (i, v) in mesh.vertices.iter().enumerate() {
            assert_eq!((v.pos_z_norm_ao >> 16) & 7, 6 + (i / 4) as u32);
        }
    }

    #[test]
    fn water_voxels_populate_water_indices_and_opaque_populate_indices() {
        let reg = MaterialRegistry::new();
        let mut world = VoxelWorld::new();
        world.fill_box([2, 0, 2], [5, 0, 5], BlockId::STONE);
        world.fill_box([2, 1, 2], [5, 1, 5], BlockId::WATER);

        let mesh = mesh_brick(&world, BrickCoord::new(0, 0, 0), &reg);
        assert!(!mesh.indices.is_empty());
        assert!(!mesh.water_indices.is_empty());
        assert_indices_ccw_winding(&mesh.vertices, &mesh.indices);
        assert_indices_ccw_winding(&mesh.vertices, &mesh.water_indices);

        for &idx in &mesh.indices {
            let mat_id = mesh.vertices[idx as usize].material_id as u16;
            assert!(!reg.get(BlockId(mat_id)).is_water);
        }
        for &idx in &mesh.water_indices {
            let mat_id = mesh.vertices[idx as usize].material_id as u16;
            assert!(reg.get(BlockId(mat_id)).is_water);
        }

        // Pure water pool emits only into water_indices and merges greedily into 6 quads
        let mut water_only = VoxelWorld::new();
        water_only.fill_box([4, 4, 4], [7, 4, 7], BlockId::WATER);
        let water_mesh = mesh_brick(&water_only, BrickCoord::new(0, 0, 0), &reg);
        assert!(water_mesh.indices.is_empty());
        assert_eq!(water_mesh.water_indices.len(), 36);
        assert_eq!(water_mesh.vertices.len(), 24);
        assert_indices_ccw_winding(&water_mesh.vertices, &water_mesh.water_indices);
    }
}
