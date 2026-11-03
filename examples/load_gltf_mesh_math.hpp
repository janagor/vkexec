#ifndef VKEXEC_EXAMPLES_LOAD_GLTF_MESH_MATH_HPP
#define VKEXEC_EXAMPLES_LOAD_GLTF_MESH_MATH_HPP

#include "load_gltf_mesh.hpp"

#include <tiny_gltf_v3.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>

namespace vkexec::examples::detail {

constexpr int gltf_component_float = TG3_COMPONENT_TYPE_FLOAT;
constexpr int gltf_component_unsigned_int = TG3_COMPONENT_TYPE_UNSIGNED_INT;
constexpr int gltf_component_unsigned_short = TG3_COMPONENT_TYPE_UNSIGNED_SHORT;
constexpr int gltf_component_unsigned_byte = TG3_COMPONENT_TYPE_UNSIGNED_BYTE;
constexpr int gltf_type_vec3 = TG3_TYPE_VEC3;
constexpr int gltf_type_vec2 = TG3_TYPE_VEC2;
constexpr int gltf_type_scalar = TG3_TYPE_SCALAR;
constexpr int gltf_mode_triangles = TG3_MODE_TRIANGLES;
constexpr std::size_t mat4_element_count = 16;
constexpr std::size_t matrix_stride = 4;
constexpr std::size_t matrix_diag_xx = 0;
constexpr std::size_t matrix_diag_yy = 5;
constexpr std::size_t matrix_diag_zz = 10;
constexpr std::size_t matrix_diag_ww = 15;
constexpr std::size_t axis_x = 0;
constexpr std::size_t axis_y = 1;
constexpr std::size_t axis_z = 2;
constexpr std::size_t axis_w = 3;
constexpr float default_material_color = 0.7F;
constexpr float ambient = 0.15F;
constexpr float fit_extent = 1.6F;
constexpr float center_scale = 0.5F;
constexpr float unit_scale = 1.0F;
constexpr float quaternion_scale = 2.0F;
constexpr std::size_t translation_col = 3;
constexpr std::size_t mat_col0_row1 = 1;
constexpr std::size_t mat_col0_row2 = 2;
constexpr std::size_t mat_col1_row0 = 4;
constexpr std::size_t mat_col1_row2 = 6;
constexpr std::size_t mat_col2_row0 = 8;
constexpr std::size_t mat_col2_row1 = 9;

struct mat4
{
  std::array<float, mat4_element_count> cols_{};
};

struct vec3
{
  float x_{ 0.0F };
  float y_{ 0.0F };
  float z_{ 0.0F };
};

inline auto identity_matrix() -> mat4
{
  mat4 matrix{};
  matrix.cols_.at(matrix_diag_xx) = 1.0F;
  matrix.cols_.at(matrix_diag_yy) = 1.0F;
  matrix.cols_.at(matrix_diag_zz) = 1.0F;
  matrix.cols_.at(matrix_diag_ww) = 1.0F;
  return matrix;
}

inline auto matrix_from_gltf(std::span<double const, mat4_element_count> source) -> mat4
{
  mat4 matrix{};
  for (std::size_t index = 0; index < mat4_element_count; ++index) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
    matrix.cols_.at(index) = static_cast<float>(source[index]);
  }
  return matrix;
}

inline auto multiply(mat4 const &lhs, mat4 const &rhs) -> mat4
{
  mat4 out{};
  for (std::size_t col = 0; col < matrix_stride; ++col) {
    for (std::size_t row = 0; row < matrix_stride; ++row) {
      float sum = 0.0F;
      for (std::size_t k = 0; k < matrix_stride; ++k) {
        sum += lhs.cols_.at((k * matrix_stride) + row) * rhs.cols_.at((col * matrix_stride) + k);
      }
      out.cols_.at((col * matrix_stride) + row) = sum;
    }
  }
  return out;
}

inline auto matrix_from_translation(vec3 translation) -> mat4
{
  mat4 matrix = identity_matrix();
  matrix.cols_.at((translation_col * matrix_stride) + axis_x) = translation.x_;
  matrix.cols_.at((translation_col * matrix_stride) + axis_y) = translation.y_;
  matrix.cols_.at((translation_col * matrix_stride) + axis_z) = translation.z_;
  return matrix;
}

inline auto matrix_from_scale(vec3 scale) -> mat4
{
  mat4 matrix = identity_matrix();
  matrix.cols_.at(matrix_diag_xx) = scale.x_;
  matrix.cols_.at(matrix_diag_yy) = scale.y_;
  matrix.cols_.at(matrix_diag_zz) = scale.z_;
  return matrix;
}

inline auto matrix_from_quaternion(float coord_x, float coord_y, float coord_z, float coord_w) -> mat4
{
  float const prod_xx = coord_x * coord_x;
  float const prod_yy = coord_y * coord_y;
  float const prod_zz = coord_z * coord_z;
  float const prod_xy = coord_x * coord_y;
  float const prod_xz = coord_x * coord_z;
  float const prod_yz = coord_y * coord_z;
  float const prod_wx = coord_w * coord_x;
  float const prod_wy = coord_w * coord_y;
  float const prod_wz = coord_w * coord_z;

  mat4 matrix = identity_matrix();
  matrix.cols_.at(matrix_diag_xx) = unit_scale - (quaternion_scale * (prod_yy + prod_zz));
  matrix.cols_.at(matrix_diag_yy) = unit_scale - (quaternion_scale * (prod_xx + prod_zz));
  matrix.cols_.at(matrix_diag_zz) = unit_scale - (quaternion_scale * (prod_xx + prod_yy));
  matrix.cols_.at(mat_col0_row1) = quaternion_scale * (prod_xy + prod_wz);
  matrix.cols_.at(mat_col1_row0) = quaternion_scale * (prod_xy - prod_wz);
  matrix.cols_.at(mat_col0_row2) = quaternion_scale * (prod_xz - prod_wy);
  matrix.cols_.at(mat_col2_row0) = quaternion_scale * (prod_xz + prod_wy);
  matrix.cols_.at(mat_col1_row2) = quaternion_scale * (prod_yz + prod_wx);
  matrix.cols_.at(mat_col2_row1) = quaternion_scale * (prod_yz - prod_wx);
  return matrix;
}

inline auto vec3_from_gltf(double const *source, vec3 fallback) -> vec3
{
  if (source == nullptr) { return fallback; }
  return vec3{
    .x_ = static_cast<float>(source[0]),// NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    .y_ = static_cast<float>(source[1]),// NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    .z_ = static_cast<float>(source[2]),// NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  };
}

inline auto matrix_from_trs(tg3_node const &node) -> mat4
{
  auto const translation = vec3_from_gltf(static_cast<double const *>(node.translation), vec3{});
  auto const scale = vec3_from_gltf(
    static_cast<double const *>(node.scale), vec3{ .x_ = unit_scale, .y_ = unit_scale, .z_ = unit_scale });
  auto rotation_x = static_cast<float>(node.rotation[0]);
  auto rotation_y = static_cast<float>(node.rotation[1]);
  auto rotation_z = static_cast<float>(node.rotation[2]);
  auto rotation_w = static_cast<float>(node.rotation[3]);
  auto const translation_matrix = matrix_from_translation(translation);
  auto const rotation_matrix = matrix_from_quaternion(rotation_x, rotation_y, rotation_z, rotation_w);
  auto const scale_matrix = matrix_from_scale(scale);
  return multiply(multiply(translation_matrix, rotation_matrix), scale_matrix);
}

inline auto mat_at(mat4 const &matrix, std::size_t column, std::size_t row) -> float
{ return matrix.cols_.at((column * matrix_stride) + row); }

inline auto transform_point(mat4 const &matrix, vec3 point) -> vec3
{
  return vec3{
    .x_ = (mat_at(matrix, axis_x, axis_x) * point.x_) + (mat_at(matrix, axis_y, axis_x) * point.y_)
          + (mat_at(matrix, axis_z, axis_x) * point.z_) + mat_at(matrix, axis_w, axis_x),
    .y_ = (mat_at(matrix, axis_x, axis_y) * point.x_) + (mat_at(matrix, axis_y, axis_y) * point.y_)
          + (mat_at(matrix, axis_z, axis_y) * point.z_) + mat_at(matrix, axis_w, axis_y),
    .z_ = (mat_at(matrix, axis_x, axis_z) * point.x_) + (mat_at(matrix, axis_y, axis_z) * point.y_)
          + (mat_at(matrix, axis_z, axis_z) * point.z_) + mat_at(matrix, axis_w, axis_z),
  };
}

inline auto transform_normal(mat4 const &matrix, vec3 normal) -> vec3
{
  return vec3{
    .x_ = (mat_at(matrix, axis_x, axis_x) * normal.x_) + (mat_at(matrix, axis_y, axis_x) * normal.y_)
          + (mat_at(matrix, axis_z, axis_x) * normal.z_),
    .y_ = (mat_at(matrix, axis_x, axis_y) * normal.x_) + (mat_at(matrix, axis_y, axis_y) * normal.y_)
          + (mat_at(matrix, axis_z, axis_y) * normal.z_),
    .z_ = (mat_at(matrix, axis_x, axis_z) * normal.x_) + (mat_at(matrix, axis_y, axis_z) * normal.y_)
          + (mat_at(matrix, axis_z, axis_z) * normal.z_),
  };
}

inline auto normalize_vec3(vec3 value) -> vec3
{
  float const length = std::sqrt((value.x_ * value.x_) + (value.y_ * value.y_) + (value.z_ * value.z_));
  if (length <= 0.0F) { return value; }
  return vec3{ .x_ = value.x_ / length, .y_ = value.y_ / length, .z_ = value.z_ / length };
}

inline auto shade_vertex(vec3 normal, std::array<float, mesh_vertex_components> const &base_color)
  -> std::array<float, mesh_vertex_components>
{
  constexpr auto inv_sqrt3 = std::numbers::inv_sqrt3_v<float>;
  float const n_dot_l = std::max(0.0F, (normal.x_ * inv_sqrt3) + (normal.y_ * inv_sqrt3) + (normal.z_ * inv_sqrt3));
  float const intensity = ambient + ((unit_scale - ambient) * n_dot_l);
  return {
    base_color.at(0) * intensity,
    base_color.at(1) * intensity,
    base_color.at(2) * intensity,
  };
}

inline auto node_local_matrix(tg3_node const &node) -> mat4
{
  if (node.has_matrix != 0) { return matrix_from_gltf(std::span<double const, mat4_element_count>(node.matrix)); }
  return matrix_from_trs(node);
}

inline auto material_color(tg3_model const &model, std::int32_t material_index)
  -> std::array<float, mesh_vertex_components>
{
  std::array<float, mesh_vertex_components> color{
    default_material_color,
    default_material_color,
    default_material_color,
  };
  if (material_index < 0) { return color; }
  if (std::cmp_greater_equal(material_index, model.materials_count)) { return color; }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  tg3_material const &material = model.materials[static_cast<std::size_t>(material_index)];
  color.at(0) = static_cast<float>(material.pbr_metallic_roughness.base_color_factor[0]);
  color.at(1) = static_cast<float>(material.pbr_metallic_roughness.base_color_factor[1]);
  color.at(2) = static_cast<float>(material.pbr_metallic_roughness.base_color_factor[2]);
  return color;
}

}// namespace vkexec::examples::detail

#endif// VKEXEC_EXAMPLES_LOAD_GLTF_MESH_MATH_HPP
