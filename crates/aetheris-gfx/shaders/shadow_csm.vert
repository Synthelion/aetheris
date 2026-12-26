#version 450

layout(location = 0) in uint in_pos_xy;
layout(location = 1) in uint in_pos_z_norm_ao;
layout(location = 2) in uint in_packed_uv;
layout(location = 3) in uint in_material_id;

struct MeshInstanceGpu {
    vec4 origin_scale;
    vec4 aabb_min_rel;
    vec4 aabb_max_rel;
    uvec4 draw_meta;
};

layout(std140, set = 0, binding = 0) uniform CsmUBO {
    mat4 light_view_proj[4];
    vec4 cascade_splits;
    vec4 bias_params;
    vec4 sky_zone_clip;
    vec4 sky_zone_flags;
} csm;

layout(std430, set = 0, binding = 1) readonly buffer InstanceBuffer {
    MeshInstanceGpu instances[];
} inst_buf;

layout(push_constant) uniform ShadowPush {
    uint cascade_idx;
} push;

void main() {
    MeshInstanceGpu inst = inst_buf.instances[gl_InstanceIndex];

    float x = float(in_pos_xy & 0xFFFFu) / 16.0;
    float y = float(in_pos_xy >> 16u) / 16.0;
    float z = float(in_pos_z_norm_ao & 0xFFFFu) / 16.0;

    vec3 local_pos = vec3(x, y, z);
    vec3 rel_pos = inst.origin_scale.xyz + local_pos * inst.origin_scale.w;

    if (csm.sky_zone_flags.x > 0.5) {
        float world_y = csm.sky_zone_flags.z + rel_pos.y;
        float horiz_r = length(rel_pos.xz - csm.sky_zone_clip.xy);
        // Clip upper-floor ceiling slabs even inside coarse LOD bricks straddling sky_y
        gl_ClipDistance[0] = csm.sky_zone_clip.z - world_y;
        // Clip outer boundary wall above ground level so it does not shadow the zone interior.
        float wall_mask = smoothstep(csm.sky_zone_flags.y + 12.0, csm.sky_zone_flags.y + 24.0, world_y);
        float radial_allow = mix(csm.sky_zone_clip.w + 200.0, csm.sky_zone_clip.w, wall_mask);
        gl_ClipDistance[1] = radial_allow - horiz_r;
    } else {
        gl_ClipDistance[0] = 1.0;
        gl_ClipDistance[1] = 1.0;
    }

    // The depth-only pass cannot alpha-test plant cards. Avoid solid rectangular shadows.
    if (((in_pos_z_norm_ao >> 16u) & 7u) >= 6u) gl_ClipDistance[0] = -1.0;
    uint cascade = min(push.cascade_idx, 3u);
    gl_Position = csm.light_view_proj[cascade] * vec4(rel_pos, 1.0);
}
