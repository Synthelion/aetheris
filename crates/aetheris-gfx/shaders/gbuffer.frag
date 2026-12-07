#version 450

layout(location = 0) in vec3 v_rel_pos;
layout(location = 1) in vec3 v_prev_rel_pos;
layout(location = 2) in vec3 v_normal;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in float v_ao;
layout(location = 5) flat in uint v_material_id;
layout(location = 6) flat in uint v_normal_id;
layout(location = 7) flat in float v_fade;

layout(location = 0) out vec4 o_albedo_ao;
layout(location = 1) out vec4 o_normal_flags;
layout(location = 2) out vec4 o_pbr;
layout(location = 3) out vec2 o_velocity;

struct MaterialGpu {
    vec4 base_color_roughness;
    vec4 emissive_metallic;
    uvec4 tex_and_flags; // tex_top, tex_side, tex_bottom, flags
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

layout(set = 0, binding = 2) uniform sampler2DArray u_albedo_tex;
layout(set = 0, binding = 3) uniform sampler2DArray u_normal_tex;
layout(set = 0, binding = 4) uniform sampler2DArray u_spec_tex;

const float BAYER_4X4[16] = float[16](
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

float bayer4x4(ivec2 p) {
    return BAYER_4X4[(p.x & 3) + ((p.y & 3) << 2)] / 16.0;
}

const vec3 FACE_TANGENTS[6] = vec3[6](
    vec3( 0.0,  0.0, -1.0), // 0: +X -> T = -Z
    vec3( 0.0,  0.0,  1.0), // 1: -X -> T = +Z
    vec3( 1.0,  0.0,  0.0), // 2: +Y -> T = +X
    vec3( 1.0,  0.0,  0.0), // 3: -Y -> T = +X
    vec3( 1.0,  0.0,  0.0), // 4: +Z -> T = +X
    vec3(-1.0,  0.0,  0.0)  // 5: -Z -> T = -X
);

const vec3 FACE_BITANGENTS[6] = vec3[6](
    vec3( 0.0,  1.0,  0.0), // 0: +X -> B = +Y
    vec3( 0.0,  1.0,  0.0), // 1: -X -> B = +Y
    vec3( 0.0,  0.0,  1.0), // 2: +Y -> B = +Z
    vec3( 0.0,  0.0, -1.0), // 3: -Y -> B = -Z
    vec3( 0.0,  1.0,  0.0), // 4: +Z -> B = +Y
    vec3( 0.0,  1.0,  0.0)  // 5: -Z -> B = +Y
);

void main() {
    if (v_fade < 0.999) {
        if (v_fade <= bayer4x4(ivec2(gl_FragCoord.xy))) {
            discard;
        }
    }

    MaterialGpu mat = mat_buf.materials[v_material_id];
    uint flags = mat.tex_and_flags.w;

    uint tex_layer = mat.tex_and_flags.y; // side
    if (v_normal_id == 2u) {
        tex_layer = mat.tex_and_flags.x; // +Y top
    } else if (v_normal_id == 3u) {
        tex_layer = mat.tex_and_flags.z; // -Y bottom
    }

    vec3 tex_coords = vec3(v_uv, float(tex_layer));
    vec3 albedo_tex = pow(max(texture(u_albedo_tex, tex_coords).rgb, vec3(1e-4)), vec3(1.08));
    vec4 norm_tex = texture(u_normal_tex, tex_coords);
    vec4 spec_tex = texture(u_spec_tex, tex_coords);

    vec3 albedo = mat.base_color_roughness.rgb * albedo_tex;

    // LabPBR _n: XY tangent normal -> reconstruct Z, then attenuate by distance to avoid sparkle.
    vec2 n_xy = norm_tex.rg * 2.0 - 1.0;
    float n_z = sqrt(max(0.0, 1.0 - clamp(dot(n_xy, n_xy), 0.0, 1.0)));
    float dist = length(v_rel_pos);
    float normal_strength = 0.82 * (1.0 - smoothstep(28.0, 220.0, dist));

    vec3 N_face = normalize(v_normal);
    uint fid = min(v_normal_id, 5u);
    vec3 T = FACE_TANGENTS[fid];
    vec3 B = FACE_BITANGENTS[fid];
    vec3 t_norm = normalize(vec3(n_xy * normal_strength, max(n_z, 1e-4)));
    vec3 perturbed_N = normalize(T * t_norm.x + B * t_norm.y + N_face * t_norm.z);

    float baked_ao = norm_tex.b;

    // LabPBR _s combined with MaterialGpu properties.
    float mat_roughness = clamp(mat.base_color_roughness.w, 0.04, 1.0);
    float spec_roughness = 1.0 - spec_tex.r;
    float roughness = (spec_tex.r > 0.001)
        ? clamp(mix(mat_roughness, spec_roughness, 0.8), 0.04, 1.0)
        : mat_roughness;

    float mat_metallic = clamp(mat.emissive_metallic.w, 0.0, 1.0);
    float lab_metal = (spec_tex.g >= (229.5 / 255.0)) ? 1.0 : 0.0;
    float metallic = clamp(max(mat_metallic, lab_metal), 0.0, 1.0);

    // LabPBR _s alpha 255 (1.0) means non-emissive; 0..254 encodes emissive intensity.
    float lab_emissive = (spec_tex.a < (254.5 / 255.0)) ? spec_tex.a : 0.0;
    float mat_emissive = max(mat.emissive_metallic.r, max(mat.emissive_metallic.g, mat.emissive_metallic.b));
    float emissive_strength = max(mat_emissive * 0.4, lab_emissive);

    float porosity_sss = spec_tex.b;

    o_albedo_ao = vec4(albedo, clamp(v_ao * baked_ao, 0.0, 1.0));
    o_normal_flags = vec4(perturbed_N, float(flags));
    o_pbr = vec4(roughness, metallic, emissive_strength, porosity_sss);

    // Unjittered screen-space motion vector (curr_uv - prev_uv)
    vec4 curr_clip = frame.unjittered_view_proj * vec4(v_rel_pos, 1.0);
    vec4 prev_clip = frame.prev_unjittered_view_proj * vec4(v_prev_rel_pos, 1.0);
    vec2 curr_uv = (curr_clip.xy / max(curr_clip.w, 1e-6)) * 0.5 + 0.5;
    vec2 prev_uv = (prev_clip.w > 1e-4)
        ? ((prev_clip.xy / prev_clip.w) * 0.5 + 0.5)
        : curr_uv;
    o_velocity = curr_uv - prev_uv;
}
