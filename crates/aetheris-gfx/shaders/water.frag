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

layout(std140, set = 0, binding = 0) uniform RenderFrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 unjittered_view_proj;
    mat4 prev_unjittered_view_proj;
    vec4 sun_dir_intensity;
    vec4 cam_world_pos_alt;   // xyz = world pos, w = cam_altitude_km
    vec4 camera_delta_near;   // xyz = cur_cam - prev_cam, w = z_near
    vec4 screen_time_jitter;  // width, height, time_sec, frame_index_f32
    vec4 jitter_and_aerial;   // jitter_ndc_x, jitter_ndc_y, prev_jitter_x, prev_jitter_y
    uvec4 quality_flags;      // shadow_pcf_taps, enable_gtao, enable_voxel_gi, water_ssr_steps
    vec4 cloud_layer_params;  // layer1_min_y, layer1_max_y, layer2_y, cloud_steps_f32
    vec4 fog_and_gi_origin;   // gi_origin_rel_x, gi_origin_rel_y, gi_origin_rel_z, gi_span_m
    vec4 floor_sky_zenith;    // xyz = zenith RGB, w = floor radius r_in
    vec4 floor_sky_horizon;   // xyz = horizon RGB, w = horizon_fog_scale
    vec4 floor_sky_params;    // x = blend (0..1), y = floor_y_world, z = sky_y_world, w = sun_intensity_scale
    vec4 floor_sky_center_rel;// xy = zone center XZ rel cam, z = cam_world_y, w = unused
} frame;

layout(std140, set = 0, binding = 1) uniform CsmUBO {
    mat4 light_view_proj[4];
    vec4 cascade_splits;
    vec4 bias_params;
    vec4 sky_zone_clip;
    vec4 sky_zone_flags;
} csm;

layout(set = 0, binding = 3) uniform sampler2D u_hdr_opaque;
layout(set = 0, binding = 4) uniform sampler2D u_opaque_depth;
layout(set = 0, binding = 5) uniform sampler2DArray u_csm_shadow;
layout(set = 0, binding = 6) uniform sampler2D u_transmittance;
layout(set = 0, binding = 7) uniform sampler2D u_sky_view;
layout(set = 0, binding = 8) uniform sampler3D u_aerial;
layout(set = 0, binding = 9) uniform sampler2D u_clouds;
layout(set = 0, binding = 10) uniform sampler3D u_froxel_fog;

const float BAYER_4X4[16] = float[16](
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

float bayer4x4(ivec2 p) {
    return BAYER_4X4[(p.x & 3) + ((p.y & 3) << 2)] / 16.0;
}

float interleaved_gradient_noise(vec2 pixel) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(pixel, magic.xy)));
}

float hash12(ivec2 p) {
    uvec2 q = uvec2(p) * uvec2(1597334673u, 3812015801u);
    uint n = (q.x ^ q.y) * 1597334673u;
    return float(n) * (1.0 / 4294967295.0);
}

vec2 hash22(ivec2 p) {
    uvec2 q = uvec2(p) * uvec2(1597334673u, 3812015801u);
    q = (q.x ^ q.y) * uvec2(1597334673u, 3812015801u);
    return vec2(q) * (1.0 / 4294967295.0);
}

float value_noise_2d(vec2 p) {
    vec2 fp = floor(p);
    ivec2 i = ivec2(fp);
    vec2 f = p - fp;
    vec2 u = f * f * (3.0 - 2.0 * f);

    float a = hash12(i);
    float b = hash12(i + ivec2(1, 0));
    float c = hash12(i + ivec2(0, 1));
    float d = hash12(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm2(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * value_noise_2d(p);
        p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.07 + vec2(11.3, 27.9);
        amp *= 0.5;
    }
    return v;
}

float D_GGX_precise(vec3 N, vec3 H, float ndh, float roughness) {
    float a = max(1e-4, roughness * roughness);
    vec3 nxh = cross(N, H);
    float sin2 = dot(nxh, nxh);
    float d = (ndh * ndh) * (a * a) + sin2;
    float s = a / max(1e-8, 1.77245385 * d);
    return s * s;
}

float G_SchlickGGX(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(1e-5, ndv * (1.0 - k) + k);
}

vec3 reconstruct_rel_pos(vec2 uv, float depth) {
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 h = frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return h.xyz / h.w;
}

float sample_csm_shadow(vec3 rel_pos) {
    float dist_m = length(rel_pos);
    if (csm.cascade_splits.w <= 0.0 || dist_m > csm.cascade_splits.w) {
        return 1.0;
    }

    int cascade = 3;
    if (dist_m < csm.cascade_splits.x * 0.90) {
        cascade = 0;
    } else if (dist_m < csm.cascade_splits.y * 0.90) {
        cascade = 1;
    } else if (dist_m < csm.cascade_splits.z * 0.90) {
        cascade = 2;
    }

    vec2 suv = vec2(0.0);
    float ref_z = 0.0;
    bool valid = false;
    for (int c = cascade; c < 4; ++c) {
        vec4 sc = csm.light_view_proj[c] * vec4(rel_pos, 1.0);
        if (abs(sc.w) < 1e-6) continue;
        vec3 proj = sc.xyz / sc.w;
        vec2 uv_c = proj.xy * 0.5 + 0.5;
        if (!any(lessThan(uv_c, vec2(0.005))) && !any(greaterThan(uv_c, vec2(0.995))) && proj.z > 0.0 && proj.z < 1.0) {
            cascade = c;
            suv = uv_c;
            ref_z = proj.z;
            valid = true;
            break;
        }
    }
    if (!valid) {
        return 1.0;
    }

    float z_span_m = 1.0 / max(length(vec3(
        csm.light_view_proj[cascade][0][2],
        csm.light_view_proj[cascade][1][2],
        csm.light_view_proj[cascade][2][2]
    )), 1e-6);
    float csm_res = (csm.bias_params.w > 1.0)
        ? csm.bias_params.w
        : float(textureSize(u_csm_shadow, 0).x);
    float texel_m = (2.0 * csm.cascade_splits[cascade]) / max(csm_res, 512.0);
    float bias = (texel_m * 0.55) / z_span_m;

    float map_z = textureLod(u_csm_shadow, vec3(suv, float(cascade)), 0.0).r;
    float lit = (ref_z - bias <= map_z) ? 1.0 : 0.0;
    float fade_end = smoothstep(csm.cascade_splits.w * 0.88, csm.cascade_splits.w, dist_m);
    return mix(lit, 1.0, fade_end);
}

// Smooth C2 quintic value noise (no C0 grid crease artifacts in analytical derivatives)
float quintic_noise_2d(vec2 p) {
    vec2 fp = floor(p);
    ivec2 i = ivec2(fp);
    vec2 f = p - fp;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float a = hash12(i);
    float b = hash12(i + ivec2(1, 0));
    float c = hash12(i + ivec2(0, 1));
    float d = hash12(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Calm, grid-free anti-aliased multi-directional swell gradient (<= +-1.2 deg peak slope)
vec2 compute_wave_gradient(vec2 world_xz, float time, float dist_m, float px_footprint) {
    const vec2 dirs[7] = vec2[7](
        normalize(vec2( 0.85,  0.52)),
        normalize(vec2(-0.62,  0.78)),
        normalize(vec2( 0.34, -0.94)),
        normalize(vec2(-0.91, -0.41)),
        normalize(vec2( 0.72, -0.69)),
        normalize(vec2(-0.27,  0.96)),
        normalize(vec2( 0.96, -0.24))
    );
    const float freqs[7]  = float[7](0.48, 0.86, 1.42, 2.18, 3.15, 4.45, 6.20);
    const float amps[7]   = float[7](0.0085, 0.0058, 0.0038, 0.0024, 0.0014, 0.0008, 0.0004);
    const float speeds[7] = float[7](0.75, 1.05, 1.38, 1.72, 2.10, 2.55, 3.05);

    float dist_atten = 1.0 / (1.0 + dist_m * 0.015);
    vec2 grad = vec2(0.0);

    for (int i = 0; i < 7; ++i) {
        float nyquist = smoothstep(2.4, 0.55, freqs[i] * max(px_footprint, 0.02));
        float fade = nyquist * mix(0.40, 1.0, dist_atten);
        float phase = dot(world_xz, dirs[i]) * freqs[i] + time * speeds[i];
        grad += dirs[i] * (cos(phase) * freqs[i] * amps[i] * fade);
    }

    // Subtle C2-smooth near-field micro-ripples (zero grid hatch artifacts)
    float rip_fade = smoothstep(1.6, 0.30, 1.15 * max(px_footprint, 0.02)) * (1.0 / (1.0 + dist_m * 0.05));
    if (rip_fade > 0.01) {
        vec2 p_rip = mat2(0.8, -0.6, 0.6, 0.8) * (world_xz * 1.15) + vec2(time * 0.24, -time * 0.19);
        float eps = 0.08;
        float r0 = quintic_noise_2d(p_rip);
        float rx = quintic_noise_2d(p_rip + vec2(eps, 0.0));
        float rz = quintic_noise_2d(p_rip + vec2(0.0, eps));
        grad += (mat2(0.8, 0.6, -0.6, 0.8) * vec2(rx - r0, rz - r0)) * (0.0035 * rip_fade / eps);
    }

    return grad;
}

// Soft wave-focused water caustic pools (smooth glowing light nets without polygon wireframe lines)
float voronoi_caustic_layer(vec2 uv, float time) {
    vec2 warp = vec2(
        quintic_noise_2d(uv * 0.9 + vec2(time * 0.25, -time * 0.18)),
        quintic_noise_2d(uv * 0.9 + vec2(-time * 0.21, time * 0.29) + vec2(4.7, 9.1))
    ) * 0.34;
    vec2 p = uv + warp;
    vec2 fp = floor(p);
    ivec2 cell = ivec2(fp);
    vec2 frac_uv = p - fp;

    float d1 = 8.0;
    float d2 = 8.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            vec2 h = hash22(cell + offset);
            vec2 pt = vec2(offset) + 0.5 + 0.34 * sin(time * 1.25 + 6.2831853 * h) - frac_uv;
            float d = length(pt);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float ridge = smoothstep(0.42, 0.02, d2 - d1);
    float pool = smoothstep(0.15, 0.88, d1);
    return clamp(ridge * 0.55 + pow(pool, 2.2) * 0.45, 0.0, 1.0);
}

vec3 sample_sky_and_clouds_reflection(vec3 origin_rel, vec3 R, vec3 L, float r_surf, vec3 sun_radiance, float aurora_jit) {
    vec3 refl_dir = normalize(vec3(R.x, max(R.y, 0.01), R.z));
    vec3 sky_col = texture(u_sky_view, skyview_uv_from_dir(r_surf, refl_dir, L)).rgb;
    float zone_blend = frame.floor_sky_params.x;
    float sun_vis = smoothstep(-0.04, 0.05, L.y);
    float night_fade = smoothstep(-0.08, 0.04, L.y);

    float day_clear = smoothstep(0.16, 0.38, L.y) * smoothstep(-0.05, 0.55, refl_dir.y);
    float sky_luma = dot(sky_col, vec3(0.2126, 0.7152, 0.0722));
    sky_col = mix(sky_col, sky_col * vec3(0.68, 0.92, 1.32) + vec3(0.0, 0.04, 0.14) * sky_luma, 0.55 * day_clear);

    if (zone_blend > 0.001) {
        float day_factor = 0.85 * sun_vis + 0.15;
        vec3 zone_refl = mix(
            frame.floor_sky_horizon.rgb,
            frame.floor_sky_zenith.rgb,
            pow(clamp(refl_dir.y, 0.0, 1.0), 0.50)
        ) * day_factor;
        float tint_w = zone_blend * mix(0.06, 0.22, smoothstep(0.14, 0.36, L.y)) * sun_vis;
        sky_col = mix(sky_col, zone_refl, tint_w);

        float twilight = smoothstep(0.02, -0.10, L.y);
        if (twilight > 0.001) {
            vec3 indigo_refl = mix(vec3(0.014, 0.022, 0.052), vec3(0.004, 0.008, 0.026), smoothstep(-0.04, 0.72, refl_dir.y));
            sky_col = mix(sky_col, indigo_refl, twilight * 0.92);
        }
    }

    if (L.y < 0.03) {
        float night_vis = smoothstep(0.03, -0.06, L.y);
        sky_col += eval_aurora_borealis(refl_dir, frame.screen_time_jitter.z, night_vis, aurora_jit) * 1.15;
    }

    // Analytical cumulus cloud reflection along R (seamless across entire water surface, never clips at screen edge)
    if (frame.cloud_layer_params.w > 0.5 && R.y > 0.02 && night_fade > 0.04) {
        float cloud_mid_y = mix(
            0.5 * (frame.cloud_layer_params.x + frame.cloud_layer_params.y),
            frame.floor_sky_params.z + 360.0,
            zone_blend
        );
        float surf_world_y = frame.cam_world_pos_alt.y + origin_rel.y;
        float t_cloud = (cloud_mid_y - surf_world_y) / max(R.y, 0.05);
        if (t_cloud > 0.0 && t_cloud < 11000.0) {
            vec2 hit_xz = frame.cam_world_pos_alt.xz + origin_rel.xz + R.xz * t_cloud;
            float time_sec = frame.screen_time_jitter.z;
            vec2 wind_xz = vec2(time_sec * 0.95, time_sec * 0.55);
            float cov = eval_cumulus_coverage_2d(hit_xz, wind_xz);
            float cloud_vis = cov * smoothstep(0.02, 0.14, R.y) * smoothstep(11000.0, 5000.0, t_cloud) * 0.82 * night_fade;
            if (cloud_vis > 0.002) {
                float cos_t = dot(refl_dir, L);
                float phase = mix(hg_phase(0.68, cos_t), hg_phase(-0.22, cos_t), 0.35);
                vec3 cloud_lit = sun_radiance * (0.36 + 1.05 * phase) + sky_col * 0.88;
                sky_col = mix(sky_col, cloud_lit, clamp(cloud_vis, 0.0, 0.82));
            }
        }
    }

    // Dampen downward reflections toward deep calm dark-teal instead of clamping to bright horizon
    float up_vis = smoothstep(-0.14, 0.06, R.y);
    sky_col = mix(
        vec3(0.003, 0.022, 0.034) * (0.35 + 0.65 * sun_vis),
        sky_col,
        up_vis
    );
    return sky_col;
}

void main() {
    if (v_fade < 0.999) {
        if (v_fade <= bayer4x4(ivec2(gl_FragCoord.xy))) {
            discard;
        }
    }

    if (frame.floor_sky_params.x > 0.5) {
        float world_y = frame.floor_sky_center_rel.z + v_rel_pos.y;
        float world_horiz_r = length(v_rel_pos.xz - frame.floor_sky_center_rel.xy);
        if (world_y >= frame.floor_sky_params.z - 2.0 || world_horiz_r >= frame.floor_sky_zenith.w + 8.0) {
            discard;
        }
    }

    vec2 screen_size = max(frame.screen_time_jitter.xy, vec2(1.0));
    vec2 screen_uv = clamp(gl_FragCoord.xy / screen_size, vec2(0.0005), vec2(0.9995));
    float time = frame.screen_time_jitter.z;
    float dist_m = length(v_rel_pos);

    vec3 V = normalize(-v_rel_pos);
    vec3 L = normalize(frame.sun_dir_intensity.xyz);
    vec2 world_xz = v_rel_pos.xz + frame.cam_world_pos_alt.xz;
    vec2 side_uv = vec2(v_rel_pos.x + v_rel_pos.z + frame.cam_world_pos_alt.x, v_rel_pos.y + frame.cam_world_pos_alt.y + time * 3.2);
    float px_footprint_top = max(length(dFdx(world_xz)), length(dFdy(world_xz)));
    float px_footprint_side = max(length(dFdx(side_uv)), length(dFdy(side_uv)));

    vec3 N = normalize(v_normal);
    if (v_normal_id == 2u) {
        vec2 grad = compute_wave_gradient(world_xz, time, dist_m, px_footprint_top);
        N = normalize(vec3(-grad.x, 1.0, -grad.y));
    } else {
        vec2 grad = compute_wave_gradient(side_uv, time * 1.4, dist_m, px_footprint_side) * 0.5;
        vec3 tangent = normalize(abs(N.x) > 0.5 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0));
        vec3 bitangent = vec3(0.0, 1.0, 0.0);
        N = normalize(N - tangent * grad.x - bitangent * grad.y);
    }

    float cam_alt = max(0.002, frame.cam_world_pos_alt.w);
    float r_surf = EARTH_RADIUS_KM + cam_alt;
    vec3 sun_trans = sample_transmittance(u_transmittance, r_surf, max(L.y, -0.02));
    float sun_vis = smoothstep(-0.04, 0.06, L.y);
    vec3 sun_radiance = sun_trans * frame.sun_dir_intensity.w * sun_vis;

    float zone_blend = frame.floor_sky_params.x;
    if (zone_blend > 0.001) {
        float hl = max(dot(frame.floor_sky_horizon.rgb, vec3(0.2126, 0.7152, 0.0722)), 0.05);
        vec3 f_tint = mix(vec3(1.0), clamp(frame.floor_sky_horizon.rgb / hl, vec3(0.25), vec3(2.2)), 0.34);
        sun_radiance = mix(sun_radiance, sun_radiance * f_tint * frame.floor_sky_params.w, zone_blend * 0.45);
    }

    vec3 sky_zenith = texture(u_sky_view, skyview_uv_from_dir(r_surf, vec3(0.0, 1.0, 0.0), L)).rgb;
    if (zone_blend > 0.001) {
        float day_factor = 0.85 * sun_vis + 0.15;
        float tint_w = zone_blend * mix(0.08, 0.24, smoothstep(0.12, 0.36, L.y)) * sun_vis;
        sky_zenith = mix(sky_zenith, frame.floor_sky_zenith.rgb * day_factor, tint_w);
    }
    vec3 sky_ambient = sky_zenith * 0.85 + vec3(0.08, 0.14, 0.22) * sun_vis;

    // 1. Reconstruct opaque seabed depth behind water
    float opaque_depth = textureLod(u_opaque_depth, screen_uv, 0.0).r;
    vec3 opaque_rel = v_rel_pos + normalize(v_rel_pos) * 20.0;
    float water_depth = 20.0;
    if (opaque_depth > 1e-7) {
        opaque_rel = reconstruct_rel_pos(screen_uv, opaque_depth);
        water_depth = max(0.0, length(opaque_rel - v_rel_pos));
    }

    // 2. Refracted UV with foreground anti-bleed guard
    vec2 refr_offset = N.xz * clamp(water_depth * 0.11, 0.0, 0.044);
    vec2 refr_uv = clamp(screen_uv + refr_offset, vec2(0.001), vec2(0.999));
    float refr_z = textureLod(u_opaque_depth, refr_uv, 0.0).r;
    if (refr_z > gl_FragCoord.z + 1e-5) {
        refr_uv = screen_uv;
        refr_z = opaque_depth;
    }

    vec3 refr_opaque_rel = opaque_rel;
    float refr_depth = water_depth;
    if (refr_z > 1e-7) {
        refr_opaque_rel = reconstruct_rel_pos(refr_uv, refr_z);
        refr_depth = max(0.0, length(refr_opaque_rel - v_rel_pos));
    } else {
        refr_depth = 20.0;
    }

    // Beer-Lambert clear turquoise shallows -> calm deep dark-teal absorption & subtle depth dispersion
    vec2 blur_px = (clamp(refr_depth * 0.45, 0.0, 1.6)) / screen_size;
    vec3 r0 = textureLod(u_hdr_opaque, refr_uv, 0.0).rgb;
    vec3 r1 = textureLod(u_hdr_opaque, clamp(refr_uv + vec2(blur_px.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).rgb;
    vec3 r2 = textureLod(u_hdr_opaque, clamp(refr_uv - vec2(blur_px.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).rgb;
    vec3 refracted_hdr = (textureLod(u_opaque_depth, clamp(refr_uv + vec2(blur_px.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).r <= gl_FragCoord.z + 1e-5
        && textureLod(u_opaque_depth, clamp(refr_uv - vec2(blur_px.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).r <= gl_FragCoord.z + 1e-5)
        ? (0.5 * r0 + 0.25 * (r1 + r2))
        : r0;
    vec3 absorption = exp(-vec3(0.84, 0.30, 0.20) * refr_depth);
    vec3 water_scatter = vec3(0.004, 0.032, 0.048) * (sky_ambient * 0.55 + sun_radiance * 0.035);
    vec3 underwater = refracted_hdr * absorption + water_scatter * (1.0 - absorption);

    // 3. Shimmering caustics on shallow seabeds.
    if (refr_z > 1e-7 && refr_depth < 14.0 && sun_vis > 0.01) {
        float seabed_shadow = sample_csm_shadow(refr_opaque_rel);
        if (seabed_shadow > 0.01) {
            vec2 seabed_xz = refr_opaque_rel.xz + frame.cam_world_pos_alt.xz;
            vec2 caustic_uv = seabed_xz - L.xz * (refr_depth / max(abs(L.y), 0.25)) * 0.45;
            float c1 = voronoi_caustic_layer(caustic_uv * 0.72, time);
            float c2 = voronoi_caustic_layer(caustic_uv * 1.18 + vec2(3.1, -1.7), -time * 0.72);
            float caustic = smoothstep(0.24, 0.92, 0.55 * c1 + 0.45 * c2);
            float dist_soft = 1.0 / (1.0 + dist_m * 0.032);
            float vert_depth = max(0.0, v_rel_pos.y - refr_opaque_rel.y);
            float depth_mask = smoothstep(0.08, 0.45, vert_depth) * exp(-vert_depth * 0.34);
            underwater += sun_radiance * seabed_shadow * absorption * caustic * depth_mask * dist_soft * 0.075;
        }
    }

    // 4. Screen-Space Reflections (SSR) with seamless sky & analytical cloud fallback
    float ign = interleaved_gradient_noise(gl_FragCoord.xy + 5.588238 * mod(frame.screen_time_jitter.w, 64.0));
    vec3 R = reflect(-V, N);
    vec3 fallback_refl = sample_sky_and_clouds_reflection(v_rel_pos, R, L, r_surf, sun_radiance, ign);

    vec3 ssr_color = vec3(0.0);
    float ssr_alpha = 0.0;
    uint ssr_steps = frame.quality_flags.w;

    if (ssr_steps > 0u) {
        float t_start = 0.25;
        float t_end = 160.0;
        float prev_t = 0.0;

        for (uint i = 0u; i < ssr_steps; ++i) {
            float frac = (float(i) + 0.375 + 0.25 * ign) / float(ssr_steps);
            float t = mix(t_start, t_end, frac * frac);
            vec3 p_rel = v_rel_pos + R * t;

            vec4 clip = frame.view_proj * vec4(p_rel, 1.0);
            if (clip.w <= frame.camera_delta_near.w) break;

            vec3 ndc = clip.xyz / clip.w;
            vec2 suv = ndc.xy * 0.5 + 0.5;
            if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) break;

            float scene_z = textureLod(u_opaque_depth, suv, 0.0).r;
            if (scene_z > 1e-7 && ndc.z <= scene_z) {
                vec3 scene_rel = reconstruct_rel_pos(suv, scene_z);
                float ray_dist = length(p_rel);
                float scene_dist = length(scene_rel);
                float step_len = max(t - prev_t, 0.0);
                float thickness = max(0.24, t * 0.036) + step_len * 0.55;

                if (ray_dist >= scene_dist && (ray_dist - scene_dist) < thickness) {
                    // 5-step binary refinement
                    float lo = prev_t;
                    float hi = t;
                    vec2 hit_uv = suv;
                    float hit_t = t;
                    float hit_z = scene_z;
                    for (int b = 0; b < 5; ++b) {
                        float mid = 0.5 * (lo + hi);
                        vec4 m_clip = frame.view_proj * vec4(v_rel_pos + R * mid, 1.0);
                        if (m_clip.w <= frame.camera_delta_near.w) {
                            lo = mid;
                            continue;
                        }
                        vec3 m_ndc = m_clip.xyz / m_clip.w;
                        vec2 m_uv = m_ndc.xy * 0.5 + 0.5;
                        float m_z = textureLod(u_opaque_depth, clamp(m_uv, vec2(0.001), vec2(0.999)), 0.0).r;
                        if (m_z > 1e-7 && m_ndc.z <= m_z) {
                            hi = mid;
                            hit_uv = m_uv;
                            hit_t = mid;
                            hit_z = m_z;
                        } else {
                            lo = mid;
                        }
                    }

                    if (all(greaterThan(hit_uv, vec2(0.0))) && all(lessThan(hit_uv, vec2(1.0)))) {
                        vec3 hit_p_rel = v_rel_pos + R * hit_t;
                        vec3 hit_scene_rel = reconstruct_rel_pos(hit_uv, hit_z);
                        float hit_ray_dist = length(hit_p_rel);
                        float hit_scene_dist = length(hit_scene_rel);
                        float hit_thickness = max(0.22, hit_t * 0.028) + step_len * 0.04;
                        if (hit_ray_dist >= hit_scene_dist - 0.10 && (hit_ray_dist - hit_scene_dist) < hit_thickness) {
                            vec2 px_step = vec2(1.25 / screen_size.x, 1.50 / screen_size.y);
                            vec3 s0 = textureLod(u_hdr_opaque, hit_uv, 0.0).rgb;
                            vec3 s1 = textureLod(u_hdr_opaque, clamp(hit_uv + vec2(px_step.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).rgb;
                            vec3 s2 = textureLod(u_hdr_opaque, clamp(hit_uv - vec2(px_step.x, 0.0), vec2(0.001), vec2(0.999)), 0.0).rgb;
                            vec3 sampled = 0.5 * s0 + 0.25 * (s1 + s2);
                            if (!any(isnan(sampled)) && !any(isinf(sampled))) {
                                vec2 edge = smoothstep(vec2(0.0), vec2(0.08), hit_uv) * (1.0 - smoothstep(vec2(0.92), vec2(1.0), hit_uv));
                                float dist_fade = 1.0 - smoothstep(t_end * 0.65, t_end, hit_t);
                                ssr_color = min(sampled, vec3(6.5));
                                ssr_alpha = edge.x * edge.y * dist_fade;
                            }
                        }
                    }
                    break;
                }
            }
            prev_t = t;
        }
    }

    vec3 reflection = mix(fallback_refl, ssr_color, ssr_alpha);

    // 5. Schlick Fresnel (F0 = 0.02) + Narrow Diamond GGX sun glints
    float ndv = max(dot(N, V), 1e-4);
    float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);

    float surf_shadow = sample_csm_shadow(v_rel_pos);
    vec3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);
    float D_glint = D_GGX_precise(N, H, ndh, 0.012);
    float G_glint = G_SchlickGGX(ndv, 0.012) * G_SchlickGGX(max(ndl, 1e-4), 0.012);
    float D_sheen = D_GGX_precise(N, H, ndh, 0.055);
    float G_sheen = G_SchlickGGX(ndv, 0.055) * G_SchlickGGX(max(ndl, 1e-4), 0.055);
    float F_sun = 0.02 + 0.98 * pow(1.0 - hdv, 5.0);
    float denom = max(4.0 * ndv * max(ndl, 1e-4), 1e-4);
    float spec_brdf = min((1.15 * D_glint * G_glint + 0.06 * D_sheen * G_sheen) * F_sun / denom, 45.0);
    vec3 sun_spec = vec3(spec_brdf) * sun_radiance * ndl * surf_shadow;

    vec3 color = mix(underwater, reflection, fresnel) + sun_spec;

    // 6. Clean shoreline foam edge (vert_depth < 0.16 && water_depth < 0.22, capped at 0.45)
    float foam_vert_depth = max(0.0, v_rel_pos.y - opaque_rel.y);
    if (opaque_depth > 1e-7 && foam_vert_depth < 0.16 && water_depth < 0.22) {
        float edge_t = 1.0 - smoothstep(0.02, 0.22, water_depth);
        float foam_noise = fbm2(world_xz * 3.6 + vec2(time * 0.42, -time * 0.31));
        float foam = clamp(edge_t * smoothstep(0.20, 0.72, foam_noise + edge_t * 0.55), 0.0, 0.45);
        vec3 foam_lit = vec3(0.92, 0.96, 1.0) * (sun_radiance * ndl * surf_shadow * 0.65 + sky_ambient * 0.85);
        color = mix(color, foam_lit, foam);
    }

    // 7. 3D Aerial Perspective Volume LUT (suppressed inside SkyZone; subtle distant haze past 350m)
    float dist_km = dist_m * 0.001;
    float aerial_w = clamp(sqrt(dist_km / max(0.5, AERIAL_MAX_DIST_KM)), 0.0, 1.0);
    vec4 aerial = texture(u_aerial, vec3(screen_uv, aerial_w));
    if (zone_blend > 0.001) {
        aerial.rgb = mix(aerial.rgb, vec3(0.0), zone_blend);
        aerial.a = mix(aerial.a, 1.0, zone_blend);
    }
    color = color * aerial.a + aerial.rgb;

    if (zone_blend > 0.001) {
        float mtn_haze = (1.0 - exp(-max(dist_m - 220.0, 0.0) * 0.00034)) * 0.52 * zone_blend;
        vec3 view_dir_n = normalize(v_rel_pos);
        vec3 horiz_phys = texture(u_sky_view, skyview_uv_from_dir(r_surf, normalize(vec3(view_dir_n.x, 0.08, view_dir_n.z)), L)).rgb;
        float sun_forward = pow(max(dot(view_dir_n, L), 0.0), 5.0);
        float day_factor = 0.85 * sun_vis + 0.15;
        vec3 cool_aerial = mix(horiz_phys * 0.72, mix(frame.floor_sky_horizon.rgb, frame.floor_sky_zenith.rgb, 0.40) * day_factor * vec3(0.72, 0.86, 1.10), 0.25);
        vec3 warm_solar = sun_radiance * 0.11 + horiz_phys * vec3(1.06, 0.94, 0.80);
        vec3 haze_col = mix(cool_aerial, warm_solar, sun_forward * 0.68);
        color = mix(color, haze_col, mtn_haze);
    }

    // 8. 3D Froxel Volumetric Fog (clamped behind water surface)
    float froxel_z = 64.0 * log(max(dist_m, 0.5) / 0.5) / log(2400.0 / 0.5);
    float froxel_w = clamp((max(froxel_z - 1.0, 0.0) + 0.5) / 64.0, 0.5 / 64.0, 63.5 / 64.0);
    vec4 fog = texture(u_froxel_fog, vec3(screen_uv, froxel_w));
    color = color * fog.a + fog.rgb;

    o_hdr = vec4(max(color, vec3(0.0)), 1.0);
}
