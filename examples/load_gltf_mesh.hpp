#ifndef VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP
#define VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP

#include <array>
#include <vkexec/error.hpp>
#include <vkexec/sender.hpp>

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

namespace detail {

  struct load_gltf_mesh_factory
  {
    std::string path_;
    bool fit_to_clip_space_{ true };

    [[nodiscard]] auto operator()() const -> vkexec::result<gltf_mesh_data>;
  };

}// namespace detail

/// Load triangle meshes from a GLTF/GLB scene into vkexec mesh arrays.
[[nodiscard]] inline auto load_gltf_mesh(std::string const &path, bool fit_to_clip_space = true)
{
  return ::vkexec::detail::defer_result(
    detail::load_gltf_mesh_factory{ .path_ = path, .fit_to_clip_space_ = fit_to_clip_space });
}

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_LOAD_GLTF_MESH_HPP
