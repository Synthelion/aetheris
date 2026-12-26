// Face pairs are X, Y, Z. The mesher maps V to Y on walls and X on caps.
vec3 block_uv(uvec4 layers, uint face, vec2 uv) {
    uint axis = (layers.w >> 4u) & 3u;
    if (axis != 0u) {
        bool end = face / 2u == (axis == 1u ? 0u : 2u);
        if (!end && (axis == 2u || face >= 4u)) uv = uv.yx;
        return vec3(uv, float(end ? layers.x : layers.y));
    }
    uint layer = face == 2u ? layers.x : (face == 3u ? layers.z : layers.y);
    return vec3(uv, float(layer));
}
