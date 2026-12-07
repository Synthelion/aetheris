// Hillaire (2020) "A Scalable and Production Ready Sky and Atmosphere Rendering Technique"
// All distances in kilometers.

const float PI = 3.14159265359;
const float EARTH_RADIUS_KM = 6360.0;
const float ATMO_RADIUS_KM = 6460.0;

// Scattering and absorption coefficients (km^-1) for cerulean sky and warm low-sun glow.
const vec3 RAYLEIGH_SCATTERING = vec3(5.20e-3, 13.80e-3, 36.80e-3);
const float RAYLEIGH_ABSORPTION = 0.0;
const float RAYLEIGH_SCALE_HEIGHT_KM = 8.0;

const float MIE_SCATTERING = 2.35e-3;
const float MIE_ABSORPTION = 0.30e-3;
const float MIE_EXTINCTION = MIE_SCATTERING + MIE_ABSORPTION;
const float MIE_SCALE_HEIGHT_KM = 1.1;
const float MIE_G = 0.78;

const vec3 OZONE_ABSORPTION = vec3(0.650e-3, 1.881e-3, 0.085e-3);

const vec3 GROUND_ALBEDO = vec3(0.22, 0.24, 0.28);
const float AERIAL_MAX_DIST_KM = 16.0;

struct MediumSample {
    vec3 scattering;
    vec3 extinction;
    vec3 rayleigh_scatter;
    float mie_scatter;
};

MediumSample sample_medium(float altitude_km) {
    float h = max(0.0, altitude_km);
    float rayleigh_density = exp(-h / RAYLEIGH_SCALE_HEIGHT_KM);
    float mie_density = exp(-h / MIE_SCALE_HEIGHT_KM);
    float ozone_density = max(0.0, 1.0 - abs(h - 25.0) / 15.0);

    MediumSample m;
    m.rayleigh_scatter = RAYLEIGH_SCATTERING * rayleigh_density;
    m.mie_scatter = MIE_SCATTERING * mie_density;
    m.scattering = m.rayleigh_scatter + vec3(m.mie_scatter);

    vec3 rayleigh_ext = m.rayleigh_scatter + vec3(RAYLEIGH_ABSORPTION * rayleigh_density);
    vec3 mie_ext = vec3(MIE_EXTINCTION * mie_density);
    vec3 ozone_ext = OZONE_ABSORPTION * ozone_density;
    m.extinction = rayleigh_ext + mie_ext + ozone_ext;
    return m;
}

float ray_sphere_intersect_nearest(vec3 ro, vec3 rd, float radius) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    if (c > 0.0 && b > 0.0) return -1.0;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    if (t0 >= 0.0) return t0;
    return t1 >= 0.0 ? t1 : -1.0;
}

float ray_sphere_intersect_exit(vec3 ro, vec3 rd, float radius) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    return -b + sqrt(disc);
}

float rayleigh_phase(float cos_theta) {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

float hg_phase(float g, float cos_theta) {
    float g2 = g * g;
    float denom = max(1e-4, 1.0 + g2 - 2.0 * g * cos_theta);
    return (1.0 / (4.0 * PI)) * (1.0 - g2) / (denom * sqrt(denom));
}

// Bruneton / Hillaire Transmittance LUT UV mapping
vec2 transmittance_uv_from_r_mu(float r, float mu) {
    float H = sqrt(max(0.0, ATMO_RADIUS_KM * ATMO_RADIUS_KM - EARTH_RADIUS_KM * EARTH_RADIUS_KM));
    float rho = sqrt(max(0.0, r * r - EARTH_RADIUS_KM * EARTH_RADIUS_KM));
    float d = max(0.0, -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + ATMO_RADIUS_KM * ATMO_RADIUS_KM)));
    float d_min = ATMO_RADIUS_KM - r;
    float d_max = rho + H;
    float x_mu = (d - d_min) / max(1e-5, d_max - d_min);
    float x_r = rho / max(1e-5, H);
    return clamp(vec2(x_mu, x_r), vec2(0.0), vec2(1.0));
}

void r_mu_from_transmittance_uv(vec2 uv, out float r, out float mu) {
    float H = sqrt(max(0.0, ATMO_RADIUS_KM * ATMO_RADIUS_KM - EARTH_RADIUS_KM * EARTH_RADIUS_KM));
    float rho = H * uv.y;
    r = sqrt(rho * rho + EARTH_RADIUS_KM * EARTH_RADIUS_KM);
    float d_min = ATMO_RADIUS_KM - r;
    float d_max = rho + H;
    float d = d_min + uv.x * (d_max - d_min);
    mu = (d <= 1e-5) ? 1.0 : clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
}

vec3 sample_transmittance(sampler2D lut, float r, float mu) {
    vec2 uv = transmittance_uv_from_r_mu(r, mu);
    return texture(lut, uv).rgb;
}

// Sky-View LUT UV mapping (non-linear horizon compression)
vec2 skyview_uv_from_dir(float r, vec3 view_dir, vec3 sun_dir) {
    float v_horizon = sqrt(max(0.0, r * r - EARTH_RADIUS_KM * EARTH_RADIUS_KM));
    float cos_beta = v_horizon / r;
    float horizon_zenith_cos = -cos_beta; // cos(pi/2 + beta) = -sqrt(r^2 - R^2)/r
    float view_zenith_cos = clamp(view_dir.y, -1.0, 1.0);

    float horizon_angle = acos(clamp(horizon_zenith_cos, -1.0, 1.0));
    float zenith_angle = acos(view_zenith_cos);
    float adj = zenith_angle - horizon_angle;

    float v;
    if (adj < 0.0) {
        float coord = clamp(-adj / max(1e-4, horizon_angle), 0.0, 1.0);
        v = 0.5 - 0.5 * sqrt(coord);
    } else {
        float coord = clamp(adj / max(1e-4, PI - horizon_angle), 0.0, 1.0);
        v = 0.5 + 0.5 * sqrt(coord);
    }

    vec2 view_horiz = vec2(view_dir.x, view_dir.z);
    vec2 sun_horiz = vec2(sun_dir.x, sun_dir.z);
    float lv = length(view_horiz);
    float ls = length(sun_horiz);
    float cos_az = (lv > 1e-5 && ls > 1e-5) ? clamp(dot(view_horiz / lv, sun_horiz / ls), -1.0, 1.0) : 1.0;
    float u = 0.5 + 0.5 * cos_az; // symmetric around sun azimuth; 1.0 = toward sun, 0.0 = anti-sun
    return clamp(vec2(u, v), vec2(0.001), vec2(0.999));
}

vec3 dir_from_skyview_uv(float r, vec2 uv, vec3 sun_dir) {
    float v_horizon = sqrt(max(0.0, r * r - EARTH_RADIUS_KM * EARTH_RADIUS_KM));
    float horizon_zenith_cos = -v_horizon / r;
    float horizon_angle = acos(clamp(horizon_zenith_cos, -1.0, 1.0));

    float zenith_angle;
    if (uv.y < 0.5) {
        float coord = 1.0 - 2.0 * uv.y;
        zenith_angle = horizon_angle * (1.0 - coord * coord);
    } else {
        float coord = 2.0 * uv.y - 1.0;
        zenith_angle = horizon_angle + (PI - horizon_angle) * (coord * coord);
    }

    float sin_z = sin(zenith_angle);
    float cos_z = cos(zenith_angle);

    float cos_az = clamp(uv.x * 2.0 - 1.0, -1.0, 1.0);
    float sin_az = sqrt(max(0.0, 1.0 - cos_az * cos_az));

    vec2 sun_horiz = vec2(sun_dir.x, sun_dir.z);
    float ls = length(sun_horiz);
    vec2 fwd = (ls > 1e-5) ? (sun_horiz / ls) : vec2(1.0, 0.0);
    vec2 right = vec2(-fwd.y, fwd.x);
    vec2 horiz = fwd * cos_az + right * sin_az;

    return normalize(vec3(horiz.x * sin_z, cos_z, horiz.y * sin_z));
}

float aurora_hash21(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p))) * uvec2(1597334673u, 3812015801u);
    uint n = (q.x ^ q.y) * 1597334673u;
    return float(n) * (1.0 / 4294967295.0);
}

float aurora_noise2(vec2 p) {
    vec2 fp = floor(p);
    vec2 f = p - fp;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = aurora_hash21(fp);
    float b = aurora_hash21(fp + vec2(1.0, 0.0));
    float c = aurora_hash21(fp + vec2(0.0, 1.0));
    float d = aurora_hash21(fp + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float atmo_fbm2(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 4; ++i) {
        v += amp * aurora_noise2(p);
        p = rot * p * 2.04 + vec2(13.4, 29.1);
        amp *= 0.5;
    }
    return v;
}

// Shared discrete cumulus coverage field in [0, 1] used by clouds, cloud shadows, and water reflections.
float eval_cumulus_coverage_2d(vec2 world_xz, vec2 wind_xz) {
    vec2 q = (world_xz + wind_xz) * 0.00105;
    float macro = atmo_fbm2(q + vec2(3.7, 9.2));
    float detail = aurora_noise2(q * 2.45 + vec2(11.1, 4.3));
    float field = macro * 0.74 + detail * 0.26;
    return smoothstep(0.47, 0.76, field);
}

// Jittered vertical undulating Aurora Borealis curtains (zero horizontal slicing).
vec3 eval_aurora_borealis(vec3 rd, float time_sec, float strength, float jitter) {
    if (strength <= 0.001 || rd.y <= 0.025) {
        return vec3(0.0);
    }

    vec3 accum = vec3(0.0);
    float horizon_fade = smoothstep(0.025, 0.20, rd.y);
    float t_shift = time_sec * 0.038;

    const int STEPS = 20;
    for (int i = 0; i < STEPS; ++i) {
        float h = (float(i) + jitter) / float(STEPS);
        float plane_alt = 0.95 + h * 1.55;
        vec2 uv = (rd.xz / max(rd.y, 0.085)) * plane_alt;

        float warp_x = aurora_noise2(uv * 0.34 + vec2(t_shift, -t_shift * 0.6)) * 2.6;
        float warp_z = aurora_noise2(uv * 0.40 + vec2(7.3 - t_shift * 0.5, t_shift * 0.8)) * 2.2;
        float ribbon1 = abs(sin(uv.x * 0.58 + uv.y * 0.32 + warp_x));
        float ribbon2 = abs(sin(uv.x * 0.39 - uv.y * 0.48 + warp_z + 1.4));

        float curtain_core1 = pow(clamp(1.0 - ribbon1, 0.0, 1.0), 2.5);
        float curtain_core2 = pow(clamp(1.0 - ribbon2, 0.0, 1.0), 3.0) * 0.68;
        float mask = smoothstep(0.28, 0.72, aurora_noise2(uv * 0.26 + vec2(4.1, 8.7)));

        float rays = aurora_noise2(vec2(uv.x * 3.4 + warp_x * 0.45, uv.y * 2.6 - t_shift * 1.3));
        float ray_mod = mix(0.60, 1.48, rays);

        float density = (curtain_core1 + curtain_core2) * mask * ray_mod;
        float vert_profile = smoothstep(0.0, 0.18, h) * exp(-max(h - 0.18, 0.0) * 2.45);

        vec3 base_emerald = vec3(0.05, 0.98, 0.54);
        vec3 mid_cyan = vec3(0.07, 0.72, 0.88);
        vec3 top_violet = vec3(0.32, 0.15, 0.65);
        vec3 curtain_col = mix(
            mix(base_emerald, mid_cyan, smoothstep(0.08, 0.55, h)),
            top_violet,
            smoothstep(0.50, 0.96, h)
        );

        accum += curtain_col * (density * vert_profile * (1.75 / float(STEPS)));
    }

    return accum * horizon_fade * strength;
}
