#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_ldr;

layout(set = 0, binding = 0) uniform sampler2D u_hdr_taa;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;

layout(std430, set = 0, binding = 2) readonly buffer ExposureBuf {
    float adapted_exposure;
    float avg_luma;
} exp_buf;

layout(std140, set = 0, binding = 3) uniform PostUbo {
    vec4 screen_params; // width, height, bloom_strength, manual_exposure
    uvec4 flags;        // enable_taa, enable_bloom, enable_auto_exposure, frame_index
} post;

// Troy Sobotka's AgX tone mapping (linear-in, linear-out for SRGB swapchain)
vec3 agx_default_contrast_approx(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

vec3 agx_tonemap(vec3 val) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    const float min_ev = -12.47393;
    const float max_ev = 4.026069;

    val = max(val, vec3(1e-6));
    val = agx_mat * val;
    val = clamp(log2(val), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = agx_mat_inv * val;

    // AgX_default_contrast_approx outputs sRGB-encoded primaries; apply punchy
    // saturation & midtone contrast with warm highlight roll-off before linearizing.
    val = clamp(val, vec3(0.0), vec3(1.0));
    // Subtle shadow toe & midtone S-curve contrast without crushing shadow detail
    val = mix(val, val * val * (3.0 - 2.0 * val), 0.08);

    // Midtone-selective vibrancy (rich greens/teals/terracottas; protected cloud/stone highlights).
    float luma_srgb = dot(val, vec3(0.2126, 0.7152, 0.0722));
    float sat_boost = mix(1.26, 1.07, smoothstep(0.45, 0.92, luma_srgb));
    val = mix(vec3(luma_srgb), val, sat_boost);

    // Subtle cool-shadow / warm-midtone split without tinting sky/cloud highlights beige.
    float highlight_guard = 1.0 - smoothstep(0.68, 0.92, luma_srgb);
    vec3 split_tint = mix(vec3(0.965, 0.985, 1.035), vec3(1.025, 1.00, 0.965), smoothstep(0.15, 0.68, luma_srgb));
    val *= mix(vec3(1.0), split_tint, highlight_guard);

    val = pow(clamp(val, vec3(0.0), vec3(1.0)), vec3(1.02));
    return pow(val, vec3(2.2));
}

void main() {
    vec3 hdr = texture(u_hdr_taa, v_uv).rgb;
    if (post.flags.y != 0u) {
        hdr += texture(u_bloom, v_uv).rgb * post.screen_params.z;
    }

    float exposure = (post.flags.z != 0u)
        ? exp_buf.adapted_exposure
        : post.screen_params.w;

    vec3 mapped = agx_tonemap(hdr * exposure);
    vec2 centered = v_uv * 2.0 - 1.0;
    float vig = clamp(1.0 - dot(centered, centered) * 0.12, 0.0, 1.0);
    mapped *= mix(0.93, 1.0, vig);
    o_ldr = vec4(mapped, 1.0);
}
