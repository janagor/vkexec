#ifndef VKEXEC_GRAPHICS_PIPELINE_RESOURCES_HPP
#define VKEXEC_GRAPHICS_PIPELINE_RESOURCES_HPP

//! \file
//! Borrowable graphics pipeline handle bag and create/destroy helpers.
//! The bag is `handles::graphics_pipeline`; the owning wrapper is `owned::graphics_pipeline`.

#include <vkexec/context.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace vkexec {

//! Default clear color components for graphics pipelines.
constexpr float default_clear_r = 0.08F;
constexpr float default_clear_g = 0.09F;
constexpr float default_clear_b = 0.12F;
constexpr float default_clear_a = 1.0F;
constexpr float depth_clear_value = 1.0F;
constexpr std::uint32_t graphics_clear_count = 2;
constexpr std::uint32_t stencil_clear_value = 0;

/**
 * Configuration for classic graphics pipelines.
 *
 * When `use_mesh_vertices` is true, the pipeline expects `mesh_vertex` attributes.
 * Set `mesh_position_only` for shaders that read only the position attribute.
 */
struct graphics_pipeline_config
{
  VkPrimitiveTopology topology_{ VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
  bool alpha_blend_{ false };
  float clear_r_{ default_clear_r };
  float clear_g_{ default_clear_g };
  float clear_b_{ default_clear_b };
  float clear_a_{ default_clear_a };
  bool depth_test_{ false };
  bool depth_write_{ true };
  bool use_mesh_vertices_{ false };
  bool mesh_position_only_{ false };
  std::uint32_t color_attachment_count_{ 1 };
};

//! Builds color + depth clear values from `cfg`.
[[nodiscard]] inline auto make_clear_values(graphics_pipeline_config const &cfg)
  -> std::array<VkClearValue, graphics_clear_count>
{
  return {
    VkClearValue{
      .color =
        VkClearColorValue{
          .float32 = { cfg.clear_r_, cfg.clear_g_, cfg.clear_b_, cfg.clear_a_ },
        },
    },
    VkClearValue{
      .depthStencil =
        VkClearDepthStencilValue{
          .depth = depth_clear_value,
          .stencil = stencil_clear_value,
        },
    },
  };
}

/**
 * Vulkan objects for one classic graphics pipeline.
 *
 * Non-owning handle bag: fill via `create` or an embedder's
 * own objects. Destroy with `destroy` (or owning
 * `graphics_pipeline`).
 *
 * `descriptor_pool` backs set loans when `binding_count > 0`. Free unused sets
 * with `free_graphics_set`, or destroy the pool via `destroy`.
 * Rebinding every frame without freeing will exhaust the pool.
 */
namespace handles {

  struct graphics_pipeline
  {
    graphics_pipeline_config cfg_{};
    VkShaderModule shader_{ VK_NULL_HANDLE };
    VkDescriptorSetLayout set_layout_{ VK_NULL_HANDLE };
    VkPipelineLayout pipeline_layout_{ VK_NULL_HANDLE };
    VkPipeline pipeline_{ VK_NULL_HANDLE };
    VkDescriptorPool descriptor_pool_{ VK_NULL_HANDLE };
    std::uint32_t binding_count_{ 0 };
    bool opaque_descriptors_{ false };
    std::vector<std::uint32_t> binding_slots_;
    std::vector<resource_kind> binding_kinds_;
  };

}// namespace handles

/**
 * Creates classic graphics Vulkan objects from SPIR-V.
 *
 * Does not allocate descriptor sets. When `storage_binding_count > 0`, creates a
 * set layout with bindings `0 .. count-1` and a descriptor pool for loans.
 * Caller owns the returned handles and must call `destroy`.
 */
[[nodiscard]] auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::span<std::uint32_t const> vertex_spirv,
  std::span<std::uint32_t const> fragment_spirv,
  std::uint32_t storage_binding_count = 0) -> result<handles::graphics_pipeline>;

//! Creates a pipeline whose descriptor layout follows a logical resource table.
[[nodiscard]] auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::span<std::uint32_t const> vertex_spirv,
  std::span<std::uint32_t const> fragment_spirv,
  resource_table const &resources) -> result<handles::graphics_pipeline>;

/**
 * Compiles GLSL to SPIR-V then creates classic graphics Vulkan objects.
 */
[[nodiscard]] auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::string_view vertex_glsl,
  std::string_view fragment_glsl,
  std::uint32_t storage_binding_count = 0) -> result<handles::graphics_pipeline>;

//! Destroys handles in `resources` and resets them to null.
auto destroy(context const &ctx, handles::graphics_pipeline &resources) noexcept -> void;

/**
 * Non-owning pair of graphics pipeline resources and a bound descriptor set.
 *
 * `pipe` must outlive use of this binding.
 */
struct bound_graphics
{
  handles::graphics_pipeline const *pipe_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
};

//! Allocates an empty descriptor set from `pipe.descriptor_pool_`.
//!
//! Return the set with `free_graphics_set` when finished, or free all sets by
//! destroying the pool via `destroy`.
[[nodiscard]] auto allocate_graphics_set(context const &ctx, handles::graphics_pipeline const &pipe)
  -> result<VkDescriptorSet>;

/**
 * Allocates a set and writes `buffers` into it.
 *
 * The returned set is loaned from `pipe.descriptor_pool_`. Call `free_graphics_set`
 * after GPU work that uses it has finished if you will allocate again.
 */
[[nodiscard]] auto bind_graphics_storage(context &ctx,
  handles::graphics_pipeline const &pipe,
  std::span<storage_binding const> buffers) -> result<bound_graphics>;

//! Allocates and writes all resource kinds supported by resource_table.
[[nodiscard]] auto bind_graphics_resources(context &ctx,
  handles::graphics_pipeline const &pipe,
  resource_table const &resources) -> result<bound_graphics>;

/**
 * Returns `set` to `pipe.descriptor_pool_`.
 *
 * No-op when `set` or the pool is null. Do not free a set still referenced by
 * in-flight command buffers.
 */
auto free_graphics_set(context const &ctx, handles::graphics_pipeline const &pipe, VkDescriptorSet set) noexcept
  -> void;

//! Pipeline / layout / optional descriptor set for one graphics draw.
struct graphics_bind
{
  VkPipeline pipeline_{ VK_NULL_HANDLE };
  VkPipelineLayout layout_{ VK_NULL_HANDLE };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  graphics_pipeline_config config_{};
  std::vector<image_use> images_;
  std::vector<buffer_use> buffers_;
  resource_metadata_state metadata_{ resource_metadata_state::none };

  //! Supply every shader-accessed resource, including all possible bindless entries.
  //! Descriptors and resources must remain valid until GPU use completes.
  [[nodiscard]] auto with_resources(std::vector<image_use> declared_images,
    std::vector<buffer_use> declared_buffers) const -> graphics_bind
  {
    auto result = *this;
    result.images_ = std::move(declared_images);
    result.buffers_ = std::move(declared_buffers);
    result.metadata_ = resource_metadata_state::complete;
    return result;
  }
};

//! Builds a `graphics_bind` from pipeline resources and an optional set.
[[nodiscard]] inline auto bind_graphics(handles::graphics_pipeline const &pipe, VkDescriptorSet set = VK_NULL_HANDLE)
  -> graphics_bind
{
  return graphics_bind{ .pipeline_ = pipe.pipeline_,
    .layout_ = pipe.pipeline_layout_,
    .set_ = set,
    .config_ = pipe.cfg_,
    .images_ = {},
    .buffers_ = {},
    .metadata_ = !pipe.opaque_descriptors_ && pipe.binding_count_ == 0 ? resource_metadata_state::complete
                                                                       : resource_metadata_state::none };
}

//! Builds a graphics binding with descriptor resources retained for graph planning.
[[nodiscard]] inline auto bind_graphics(handles::graphics_pipeline const &pipe,
  VkDescriptorSet set,
  resource_table const &table) -> graphics_bind
{
  auto bind = bind_graphics(pipe, set);
  bind.metadata_ = !pipe.opaque_descriptors_ && table.size() == pipe.binding_count_
                       && pipe.binding_slots_.size() == pipe.binding_count_
                       && pipe.binding_kinds_.size() == pipe.binding_count_
                     ? resource_metadata_state::complete
                     : resource_metadata_state::partial;
  std::vector<bool> seen(pipe.binding_count_);
  for (auto const &entry : table.entries()) {
    auto const &resource = entry.resource_;
    auto const found = std::ranges::find(pipe.binding_slots_, entry.slot_);
    if (found == pipe.binding_slots_.end()) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    auto const index = static_cast<std::size_t>(found - pipe.binding_slots_.begin());
    if (index >= seen.size() || seen.at(index) || index >= pipe.binding_kinds_.size()
        || resource.kind_ != pipe.binding_kinds_.at(index)) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    seen.at(index) = true;
    if (resource.kind_ == resource_kind::sampler) { continue; }
    if (resource.kind_ == resource_kind::storage_buffer) {
      if (resource.buffer_ == VK_NULL_HANDLE || resource.byte_size_ == 0) {
        bind.metadata_ = resource_metadata_state::partial;
        continue;
      }
      bind.buffers_.push_back(buffer_use{ .buffer_ = resource.buffer_,
        .size_ = resource.byte_size_,
        .usage_ = buffer_usage::storage_graphics,
        .access_ = resource_access::read_write });
      continue;
    }
    if (resource.image_ == VK_NULL_HANDLE || resource.image_range_.aspectMask == 0) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    bind.images_.push_back(image_use{ .image_ = resource.image_,
      .range_ = resource.image_range_,
      .usage_ =
        resource.kind_ == resource_kind::sampled_image ? image_usage::sampled_graphics : image_usage::storage_graphics,
      .access_ = resource.kind_ == resource_kind::sampled_image ? resource_access::read : resource_access::read_write,
      .initial_layout_ = resource.initial_layout_,
      .layout_ = resource.image_layout_ });
  }
  if (std::ranges::find(seen, false) != seen.end()) { bind.metadata_ = resource_metadata_state::partial; }
  return bind;
}

//! Vertex/index buffer handles for an indexed mesh draw.
struct mesh_draw
{
  VkBuffer vertex_buffer_{ VK_NULL_HANDLE };
  VkBuffer index_buffer_{ VK_NULL_HANDLE };
  std::uint32_t index_count_{ 0 };
  std::uint32_t first_index_{ 0 };
};

//! Begins a render pass using clear values from `cfg`.
auto begin_graphics_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg) -> void;

//! Ends the current render pass on `cmd`.
inline auto end_graphics_pass(VkCommandBuffer cmd) -> void { vkCmdEndRenderPass(cmd); }

/**
 * Requires a recording command buffer and an active compatible render pass.
 * The render pass and command buffer remain open.
 */
auto record_draw(VkCommandBuffer cmd, graphics_bind const &bind, VkExtent2D extent, std::uint32_t vertex_count) -> void;

//! Records an indexed mesh draw; the active render pass and command buffer remain open.
auto record_draw(VkCommandBuffer cmd, graphics_bind const &bind, VkExtent2D extent, mesh_draw const &drawn) -> void;

/**
 * Requires a recording command buffer with no active render pass. Begins a
 * render pass, records a non-indexed draw, and ends the pass. `cmd` remains recording.
 */
auto record_draw_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg,
  graphics_bind const &bind,
  std::uint32_t vertex_count) -> void;

//! Records a mesh draw in a complete render pass; `cmd` remains recording.
auto record_draw_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg,
  graphics_bind const &bind,
  mesh_draw const &drawn) -> void;

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_PIPELINE_RESOURCES_HPP
