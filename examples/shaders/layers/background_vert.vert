#version 450
layout(location = 0) out vec3 vColor;
void main() {
  vec2 pos[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vec3 col[3] = vec3[](vec3(0.08, 0.10, 0.35), vec3(0.45, 0.12, 0.55), vec3(0.10, 0.40, 0.50));
  gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
  vColor = col[gl_VertexIndex];
}
