#ifndef VKEXEC_EXAMPLES_GRAPHICS_PIPELINE_HPP
#define VKEXEC_EXAMPLES_GRAPHICS_PIPELINE_HPP

#include <vkexec/resource_table.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>
#include <span>

namespace vkexec {
struct storage_binding;
}

namespace vkexec::examples {

struct pipeline_settings
{
  VkPrimitiveTopology topology_{ VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
  bool alpha_blend_{ false };
  bool depth_test_{ false };
  bool mesh_vertices_{ false };
  bool mesh_position_only_{ false };
  std::uint32_t color_attachments_{ 1 };
};

class graphics_pipeline
{
public:
  graphics_pipeline(VkDevice device,
    VkRenderPass render_pass,
    pipeline_settings settings,
    std::span<std::uint32_t const> vertex_spirv,
    std::span<std::uint32_t const> fragment_spirv,
    resource_table const &resources = {});
  ~graphics_pipeline();
  graphics_pipeline(graphics_pipeline const &) = delete;
  auto operator=(graphics_pipeline const &) -> graphics_pipeline & = delete;
  graphics_pipeline(graphics_pipeline &&) noexcept;
  auto operator=(graphics_pipeline &&) noexcept -> graphics_pipeline &;

  [[nodiscard]] auto handle() const noexcept -> VkPipeline;
  [[nodiscard]] auto layout() const noexcept -> VkPipelineLayout;
  [[nodiscard]] auto descriptors() const noexcept -> VkDescriptorSet;

private:
  struct state;
  std::unique_ptr<state> state_;
};

[[nodiscard]] auto storage_resources(std::span<storage_binding const> buffers) -> resource_table;
auto set_viewport(VkCommandBuffer cmd, VkExtent2D extent) -> void;
auto begin_color_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  VkClearColorValue color) -> void;

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_GRAPHICS_PIPELINE_HPP
