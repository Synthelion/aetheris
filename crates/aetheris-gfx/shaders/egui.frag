#version 450

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 0) uniform sampler2D u_font_tex;

void main() {
    vec4 tex = texture(u_font_tex, v_uv);
    // Texture is uploaded as R8G8B8A8_SRGB so tex.rgb is already linear
    o_color = v_color * tex;
}
