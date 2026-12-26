#version 450

layout(location = 0) in uint in_pos_xy;
layout(location = 1) in uint in_pos_z_norm_ao;
layout(location = 2) in uint in_packed_uv;
layout(location = 3) in uint in_material_id;

layout(location = 0) out vec3 v_rel_pos;
layout(location = 1) out vec3 v_prev_rel_pos;
layout(location = 2) out vec3 v_normal;
layout(location = 3) out vec2 v_uv;
layout(location = 4) out float v_ao;
layout(location = 5) flat out uint v_material_id;
layout(location = 6) flat out uint v_normal_id;
layout(location = 7) flat out float v_fade;

struct MaterialGpu {
    vec4 base_color_roughness;
    vec4 emissive_metallic;
    uvec4 tex_and_flags; // tex_top, tex_side, tex_bottom, flags (bit 2 = foliage)
};

struct MeshInstanceGpu {
    vec4 origin_scale;
    vec4 aabb_min_rel;
    vec4 aabb_max_rel;
    uvec4 draw_meta;
};

layout(std140, set = 0, binding = 0) uniform RenderFrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 unjittered_view_proj;
    mat4 prev_unjittered_view_proj;
    vec4 sun_dir_intensity;
    vec4 cam_world_pos_alt;
    vec4 camera_delta_near;
    vec4 screen_time_jitter;
    vec4 jitter_and_aerial;
    uvec4 quality_flags;
    vec4 cloud_layer_params;
    vec4 fog_and_gi_origin;
    vec4 floor_sky_zenith;
    vec4 floor_sky_horizon;
    vec4 floor_sky_params;
    vec4 floor_sky_center_rel;
} frame;

layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer {
    MaterialGpu materials[];
} mat_buf;

layout(std430, set = 0, binding = 5) readonly buffer InstanceBuffer {
    MeshInstanceGpu instances[];
} inst_buf;

vec3 foliage_wind_offset(vec3 wpos, float time_sec) {
    float p1 = wpos.x * 0.85 + wpos.z * 0.55 + time_sec * 1.85;
    float p2 = wpos.y * 1.15 - wpos.x * 0.45 + wpos.z * 0.72 + time_sec * 2.40;
    float gust = 0.70 + 0.30 * sin(wpos.x * 0.14 + wpos.z * 0.11 + time_sec * 0.65);
    return vec3(
        sin(p1) * 0.038 + cos(p2 * 1.3) * 0.014,
        sin(p1 * 1.4 + p2) * 0.012,
        cos(p2) * 0.036 + sin(p1 * 0.9) * 0.014
    ) * gust;
}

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

    vec3 local_pos = vec3(x, y, z);
    vec3 rel_pos = inst.origin_scale.xyz + local_pos * inst.origin_scale.w;
    vec3 prev_rel_pos = rel_pos + frame.camera_delta_near.xyz;

    uint mat_flags = mat_buf.materials[in_material_id].tex_and_flags.w;
    if ((mat_flags & 4u) != 0u && inst.origin_scale.w <= 1.01) {
        float cam_dist = length(rel_pos);
        float wind_fade = 1.0 - smoothstep(80.0, 130.0, cam_dist);
        if (normal_id >= 6u) wind_fade *= 1.0 - v_tile;
        if (wind_fade > 0.001) {
            vec3 wpos = frame.cam_world_pos_alt.xyz + rel_pos;
            float t_now = frame.screen_time_jitter.z;
            rel_pos += foliage_wind_offset(wpos, t_now) * wind_fade;
            prev_rel_pos += foliage_wind_offset(wpos, max(0.0, t_now - (1.0 / 60.0))) * wind_fade;
        }
    }

    v_rel_pos = rel_pos;
    v_prev_rel_pos = prev_rel_pos;
    v_normal = normal_id >= 6u ? vec3(0.0, 1.0, 0.0) : NORMALS[min(normal_id, 5u)];
    v_uv = vec2(u_tile, v_tile) * (normal_id >= 6u ? 1.0 : inst.origin_scale.w);
    v_ao = float(ao_bits) / 3.0;
    v_material_id = in_material_id;
    v_normal_id = min(normal_id, 5u);
    v_fade = inst.aabb_max_rel.w;

    gl_Position = frame.view_proj * vec4(rel_pos, 1.0);
}
