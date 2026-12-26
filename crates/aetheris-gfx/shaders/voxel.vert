#version 450

layout(location = 0) in uint in_pos_xy;
layout(location = 1) in uint in_pos_z_norm_ao;
layout(location = 2) in uint in_packed_uv;
layout(location = 3) in uint in_material_id;

layout(location = 0) out vec3 v_rel_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out float v_ao;
layout(location = 4) flat out uint v_material_id;
layout(location = 5) flat out uint v_normal_id;
layout(location = 6) flat out float v_fade;

struct MeshInstanceGpu {
    vec4 origin_scale;
    vec4 aabb_min_rel;
    vec4 aabb_max_rel;
    uvec4 draw_meta;
};

layout(set = 0, binding = 0) uniform FrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 sun_dir_intensity;
    vec4 cam_alt_km_aerial_max;
    vec4 screen_params; // width, height, exposure, time_sec
} frame;

layout(std430, set = 0, binding = 6) readonly buffer InstanceBuffer {
    MeshInstanceGpu instances[];
} inst_buf;

const vec3 NORMALS[6] = vec3[6](
    vec3( 1.0,  0.0,  0.0), // 0: +X
    vec3(-1.0,  0.0,  0.0), // 1: -X
    vec3( 0.0,  1.0,  0.0), // 2: +Y
    vec3( 0.0, -1.0,  0.0), // 3: -Y
    vec3( 0.0,  0.0,  1.0), // 4: +Z
    vec3( 0.0,  0.0, -1.0)  // 5: -Z
);

void main() {
    MeshInstanceGpu inst = inst_buf.instances[gl_InstanceIndex];

    float x = float(in_pos_xy & 0xFFFFu) / 16.0;
    float y = float(in_pos_xy >> 16u) / 16.0;
    float z = float(in_pos_z_norm_ao & 0xFFFFu) / 16.0;
    uint normal_id = (in_pos_z_norm_ao >> 16u) & 7u;
    uint ao_bits = (in_pos_z_norm_ao >> 19u) & 3u;

    float u_tile = float(in_packed_uv & 0xFFFFu) / 16.0;
    float v_tile = float(in_packed_uv >> 16u) / 16.0;

    vec3 rel_pos = inst.origin_scale.xyz + vec3(x, y, z) * inst.origin_scale.w;

    v_rel_pos = rel_pos;
    v_normal = normal_id >= 6u ? vec3(0.0, 1.0, 0.0) : NORMALS[min(normal_id, 5u)];
    v_uv = vec2(u_tile, v_tile) * (normal_id >= 6u ? 1.0 : inst.origin_scale.w);
    v_ao = float(ao_bits) / 3.0;
    v_material_id = in_material_id;
    v_normal_id = normal_id;
    v_fade = inst.aabb_max_rel.w;

    gl_Position = frame.view_proj * vec4(rel_pos, 1.0);
}
