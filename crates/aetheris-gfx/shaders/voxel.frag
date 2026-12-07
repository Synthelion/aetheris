#version 450
#extension GL_GOOGLE_include_directive : require
#include "atmosphere_common.glsl"

layout(location = 0) in vec3 v_rel_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in float v_ao;
layout(location = 4) flat in uint v_material_id;
layout(location = 5) flat in uint v_normal_id;
layout(location = 6) flat in float v_fade;

layout(location = 0) out vec4 o_hdr;

struct MaterialGpu {
    vec4 base_color_roughness;
    vec4 emissive_metallic;
    uvec4 tex_and_flags; // tex_top, tex_side, tex_bottom, flags
};

layout(set = 0, binding = 0) uniform FrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 sun_dir_intensity;
    vec4 cam_alt_km_aerial_max;
    vec4 screen_params; // width, height, exposure, time_sec
} frame;

layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer {
    MaterialGpu materials[];
} mat_buf;

layout(set = 0, binding = 2) uniform sampler2DArray u_textures;
layout(set = 0, binding = 3) uniform sampler2D u_transmittance;
layout(set = 0, binding = 4) uniform sampler2D u_sky_view;
layout(set = 0, binding = 5) uniform sampler3D u_aerial;

float D_GGX(float ndh, float roughness) {
    float a = max(0.04, roughness * roughness);
    float a2 = a * a;
    float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(1e-5, PI * d * d);
}

float G_SchlickGGX(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(1e-5, ndv * (1.0 - k) + k);
}

const float BAYER_4X4[16] = float[16](
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

float bayer4x4(ivec2 p) {
    return BAYER_4X4[(p.x & 3) + ((p.y & 3) << 2)] / 16.0;
}

void main() {
    if (v_fade < 0.999) {
        if (v_fade <= bayer4x4(ivec2(gl_FragCoord.xy))) {
            discard;
        }
    }

    MaterialGpu mat = mat_buf.materials[v_material_id];
    uint flags = mat.tex_and_flags.w;
    bool is_water = (flags & 1u) != 0u;

    uint tex_layer = mat.tex_and_flags.y; // side
    if (v_normal_id == 2u) {
        tex_layer = mat.tex_and_flags.x; // +Y top
    } else if (v_normal_id == 3u) {
        tex_layer = mat.tex_and_flags.z; // -Y bottom
    }

    vec3 tex_sample = texture(u_textures, vec3(v_uv, float(tex_layer))).rgb;
    vec3 albedo = mat.base_color_roughness.rgb * tex_sample;
    float roughness = clamp(mat.base_color_roughness.w, 0.05, 1.0);
    float metallic = clamp(mat.emissive_metallic.w, 0.0, 1.0);
    vec3 emissive = mat.emissive_metallic.rgb;

    vec3 N = normalize(v_normal);
    vec3 V = normalize(-v_rel_pos);
    vec3 L = normalize(frame.sun_dir_intensity.xyz);
    vec3 H = normalize(V + L);

    float cam_alt = max(0.002, frame.cam_alt_km_aerial_max.x);
    float r_surf = EARTH_RADIUS_KM + cam_alt;
    vec3 sun_trans = sample_transmittance(u_transmittance, r_surf, max(L.y, -0.05));
    float sun_vis = smoothstep(-0.04, 0.05, L.y);
    vec3 sun_radiance = sun_trans * frame.sun_dir_intensity.w * sun_vis;

    // Subtle procedural wave normal perturbation on water
    if (is_water && v_normal_id == 2u) {
        float t = frame.screen_params.w;
        float w1 = sin(v_uv.x * 2.1 + t * 1.4) * cos(v_uv.y * 1.9 - t * 1.1);
        float w2 = sin((v_uv.x + v_uv.y) * 3.7 - t * 2.1);
        N = normalize(N + vec3(w1 * 0.06, 0.0, w2 * 0.06));
        roughness = 0.06;
    }

    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 1e-4);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);

    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    vec3 F = f0 + (1.0 - f0) * pow(1.0 - hdv, 5.0);
    float D = D_GGX(ndh, roughness);
    float G = G_SchlickGGX(ndv, roughness) * G_SchlickGGX(max(ndl, 1e-4), roughness);
    vec3 spec = (D * G * F) / max(4.0 * ndv * max(ndl, 1e-4), 1e-4);
    vec3 kd = (vec3(1.0) - F) * (1.0 - metallic);

    vec3 direct = (kd * albedo / PI + spec) * sun_radiance * ndl;

    // Hemisphere sky ambient from Hillaire Sky-View LUT + warm ground bounce
    // Ensures undersides of floating islands and colonnade ceilings retain sculptural readability.
    vec3 zenith_sky = texture(u_sky_view, skyview_uv_from_dir(r_surf, vec3(0.0, 1.0, 0.0), L)).rgb;
    vec3 normal_sky = texture(u_sky_view, skyview_uv_from_dir(r_surf, normalize(vec3(N.x, max(N.y, 0.08), N.z)), L)).rgb;
    vec3 ground_bounce = (zenith_sky * 0.25 + sun_radiance * 0.04) * vec3(0.32, 0.30, 0.28);

    float hemi_w = N.y * 0.5 + 0.5;
    vec3 ambient_irradiance = mix(ground_bounce, mix(zenith_sky, normal_sky, 0.65) * 0.85, hemi_w);
    float ao_factor = mix(0.34, 1.0, v_ao);

    // Environment specular IBL so metals (gold trim, obsidian) reflect sky & ground bounce even in shadow
    vec3 R_env = reflect(-V, N);
    vec3 env_sky = texture(u_sky_view, skyview_uv_from_dir(r_surf, vec3(R_env.x, max(R_env.y, 0.02), R_env.z), L)).rgb;
    vec3 env_refl = mix(env_sky, ground_bounce * 1.5, smoothstep(0.15, -0.35, R_env.y));
    vec3 env_fresnel = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
    vec3 indirect_spec = env_refl * env_fresnel * (1.0 - roughness * 0.65) * ao_factor;

    vec3 indirect = kd * albedo * ambient_irradiance * ao_factor + indirect_spec;

    vec3 color = direct + indirect + emissive;

    // Water Fresnel sky reflection
    if (is_water) {
        vec3 R = reflect(-V, N);
        vec3 refl_sky = texture(u_sky_view, skyview_uv_from_dir(r_surf, R, L)).rgb;
        float fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
        vec3 deep_tint = vec3(0.04, 0.22, 0.30) * (ambient_irradiance + sun_radiance * 0.15);
        color = mix(deep_tint + direct * 0.25, refl_sky + spec * sun_radiance * ndl, clamp(fresnel * 1.15, 0.08, 0.95));
    }

    // 3D Aerial Perspective Volume LUT
    vec2 screen_uv = clamp(gl_FragCoord.xy / frame.screen_params.xy, vec2(0.0), vec2(1.0));
    float dist_km = length(v_rel_pos) * 0.001;
    float slice_w = clamp(sqrt(dist_km / max(0.5, frame.cam_alt_km_aerial_max.y)), 0.0, 1.0);
    vec4 aerial = texture(u_aerial, vec3(screen_uv, slice_w));
    color = color * aerial.a + aerial.rgb;

    o_hdr = vec4(max(color, vec3(0.0)), 1.0);
}
