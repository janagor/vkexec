#ifndef VKEXEC_PRIVATE_DESCRIPTOR_HEAP_STRATEGY_HPP
#define VKEXEC_PRIVATE_DESCRIPTOR_HEAP_STRATEGY_HPP

#include <vkexec/detail/descriptor_backend.hpp>
#include <vkexec_extensions/descriptor_heap/resource_table.hpp>

namespace vkexec::detail {

struct heap_descriptor_backend
{
  using bound_type = heap_index_map;
  using lower_env = heap_table_lower_env;

  [[nodiscard]] static constexpr auto pipeline_create_flags() noexcept -> VkPipelineCreateFlags2
  { return VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT; }

  template<class Resources>
  [[nodiscard]] static auto create_set_and_pipeline_layout(VkDevice /*device*/,
    Resources & /*resources*/,
    descriptor_layout_info const & /*info*/) -> status
  { return {}; }

  template<class Resources>
  [[nodiscard]] static auto create_descriptor_pool(VkDevice /*device*/,
    Resources & /*resources*/,
    descriptor_layout_info const & /*info*/) -> status
  { return {}; }

  template<class Resources> static auto destroy_binding_objects(VkDevice /*device*/, Resources &resources) -> void
  {
    resources.pipeline_layout_ = VK_NULL_HANDLE;
    resources.descriptor_pool_ = VK_NULL_HANDLE;
    resources.set_layout_ = VK_NULL_HANDLE;
  }

  template<class Bind>
  static auto bind_resources(VkCommandBuffer /*cmd*/, VkPipelineBindPoint /*bind_point*/, Bind const & /*bind*/) -> void
  {}

  template<class Bind>
  [[nodiscard]] static auto push(context const *ctx,
    VkCommandBuffer cmd,
    VkPipelineBindPoint bind_point,
    Bind const & /*bind*/,
    std::span<std::byte const> bytes) -> status
  { return push_bytes(ctx, cmd, bind_point, bytes); }

  [[nodiscard]] static auto
    lower(context &ctx, handles::compute_pipeline const &pipe, resource_table const &table, lower_env const &env)
      -> result<bound_type>;

  [[nodiscard]] static auto make_bind(handles::compute_pipeline const &pipe, bound_type const & /*bound*/)
    -> compute_bind
  {
    // Descriptor-heap binds do not yet retain a logical resource table for graph synchronization.
    compute_bind bind{};
    bind.pipeline_ = pipe.pipeline_;
    bind.layout_ = pipe.pipeline_layout_;
    return bind;
  }

  static auto release(context & /*ctx*/, handles::compute_pipeline const & /*pipe*/, bound_type const & /*bound*/)
    -> void
  {}

private:
  [[nodiscard]] static auto push_bytes(context const *ctx,
    VkCommandBuffer cmd,
    VkPipelineBindPoint bind_point,
    std::span<std::byte const> bytes) -> status;
};

static_assert(descriptor_backend<heap_descriptor_backend>);

}// namespace vkexec::detail

#endif// VKEXEC_PRIVATE_DESCRIPTOR_HEAP_STRATEGY_HPP
