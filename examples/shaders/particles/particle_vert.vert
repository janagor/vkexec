#version 450
layout(set = 0, binding = 0) readonly buffer PosX { float data[]; } pos_x;
layout(set = 0, binding = 1) readonly buffer PosY { float data[]; } pos_y;
layout(set = 0, binding = 2) readonly buffer ColR { float data[]; } col_r;
layout(set = 0, binding = 3) readonly buffer ColG { float data[]; } col_g;
layout(set = 0, binding = 4) readonly buffer ColB { float data[]; } col_b;
layout(set = 0, binding = 5) readonly buffer ColA { float data[]; } col_a;
layout(location = 0) out vec4 vColor;
void main() {
  uint i = gl_VertexIndex;
  gl_Position = vec4(pos_x.data[i], pos_y.data[i], 0.0, 1.0);
  gl_PointSize = 3.0;
  vColor = vec4(col_r.data[i], col_g.data[i], col_b.data[i], col_a.data[i]);
}
