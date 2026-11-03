#ifndef VKEXEC_GRAPHICS_MESH_HPP
#define VKEXEC_GRAPHICS_MESH_HPP

//! \file
//! Allocator-neutral mesh buffer facts for graphics recording.

#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace vkexec {

constexpr std::size_t mesh_vertex_components = 3;

struct mesh_vertex
{
  std::array<float, mesh_vertex_components> position_{};
  std::array<float, mesh_vertex_components> color_{};
  std::array<float, mesh_vertex_components> normal_{};
  std::array<float, 2> texcoord_{};
};

namespace handles {

  struct mesh
  {
    VkBuffer vertex_buffer_{ VK_NULL_HANDLE };
    VkBuffer index_buffer_{ VK_NULL_HANDLE };
    std::uint32_t vertex_count_{ 0 };
    std::uint32_t index_count_{ 0 };
  };

}// namespace handles

namespace graphics {
  using mesh = handles::mesh;
}// namespace graphics

[[nodiscard]] inline auto make_mesh_draw(handles::mesh const &buffers) noexcept -> mesh_draw
{
  return mesh_draw{
    .vertex_buffer_ = buffers.vertex_buffer_,
    .index_buffer_ = buffers.index_buffer_,
    .index_count_ = buffers.index_count_,
  };
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_MESH_HPP
