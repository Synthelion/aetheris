#version 450
#extension GL_GOOGLE_include_directive : require
#include "atmosphere_common.glsl"

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 o_hdr;

layout(set = 0, binding = 0) uniform AtmosphereUBO {
    mat4 inv_view_proj;
    vec4 sun_dir_intensity;
    vec4 cam_alt_km_aerial_max;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D u_sky_view;
layout(set = 0, binding = 2) uniform sampler2D u_transmittance;

void main() {
    vec4 world_pt = ubo.inv_view_proj * vec4(v_ndc, 0.5, 1.0);
    vec3 rd = normalize(world_pt.xyz / world_pt.w);
    vec3 sun_dir = normalize(ubo.sun_dir_intensity.xyz);

    float cam_alt = max(0.002, ubo.cam_alt_km_aerial_max.x);
    float r = EARTH_RADIUS_KM + cam_alt;

    vec2 sky_uv = skyview_uv_from_dir(r, rd, sun_dir);
    vec3 sky = texture(u_sky_view, sky_uv).rgb;

    // Physical solar disc + atmospheric transmittance + subtle limb darkening
    float cos_theta = dot(rd, sun_dir);
    float sun_ang_rad = radians(0.55);
    float cos_edge = cos(sun_ang_rad);
    float cos_halo = cos(sun_ang_rad * 6.0);

    vec3 ro = vec3(0.0, r, 0.0);
    float hits_earth = (ray_sphere_intersect_nearest(ro, rd, EARTH_RADIUS_KM) > 0.0) ? 0.0 : 1.0;

    if (hits_earth > 0.5) {
        vec3 sun_trans = sample_transmittance(u_transmittance, r, rd.y);
        float disc = smoothstep(cos_edge - 0.00004, cos_edge + 0.00002, cos_theta);
        float mu_limb = clamp((cos_theta - cos_edge) / max(1e-6, 1.0 - cos_edge), 0.0, 1.0);
        float limb = pow(mu_limb, 0.35);
        vec3 sun_disc = sun_trans * ubo.sun_dir_intensity.w * 28.0 * disc * mix(0.65, 1.0, limb);

        float halo = pow(clamp((cos_theta - cos_halo) / (1.0 - cos_halo), 0.0, 1.0), 4.0);
        vec3 sun_halo = sun_trans * ubo.sun_dir_intensity.w * 0.14 * halo;
        sky += sun_disc + sun_halo;
    }

    o_hdr = vec4(max(sky, vec3(0.0)), 1.0);
}
