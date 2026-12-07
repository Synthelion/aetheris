#version 450

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in uint in_color;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_uv;

layout(push_constant) uniform EguiPush {
    vec2 screen_size;
} push;

vec3 srgb_to_linear(vec3 c) {
    return pow(clamp(c, vec3(0.0), vec3(1.0)), vec3(2.2));
}

void main() {
    vec4 srgba = unpackUnorm4x8(in_color);
    v_color = vec4(srgb_to_linear(srgba.rgb), srgba.a);
    v_uv = in_uv;
    vec2 ndc = (in_pos / push.screen_size) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
