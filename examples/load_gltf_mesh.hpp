#ifndef VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP
#define VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP

#include <array>
#include <vkexec/detail/result.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vkexec::examples {

inline constexpr std::size_t mesh_vertex_components = 3;

struct mesh_vertex
{
  std::array<float, mesh_vertex_components> position_{};
  std::array<float, mesh_vertex_components> color_{};
  std::array<float, mesh_vertex_components> normal_{};
  std::array<float, 2> texcoord_{};
};

struct gltf_mesh_data
{
  struct primitive_draw
  {
    std::uint32_t first_index_{};
    std::uint32_t index_count_{};
    std::int32_t material_index_{ -1 };
  };

  std::vector<mesh_vertex> vertices_;
  std::vector<std::uint32_t> indices_;
  std::vector<primitive_draw> draws_;
  std::vector<std::string> base_color_textures_;
};

/// Load triangle meshes from a GLTF/GLB scene into example mesh arrays.
[[nodiscard]] auto load_gltf_mesh(std::string const &path, bool fit_to_clip_space = true)
  -> vkexec::detail::result<gltf_mesh_data>;

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP
