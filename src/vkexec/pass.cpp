#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/detail/descriptor_backend.hpp>
#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/detail/record_with_binding.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan_core.h>

#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/submission_id.hpp"

namespace vkexec {

namespace detail {

  auto allocate_submission_id() noexcept -> std::uint64_t
  {
    static std::atomic<std::uint64_t> next_id{ first_submission_id };
    return next_id.fetch_add(1, std::memory_order_relaxed);
  }

}// namespace detail

auto bind_compute(handles::compute_pipeline const &pipe, VkDescriptorSet set) -> compute_bind
{
  return compute_bind{ .pipeline_ = pipe.pipeline_, .layout_ = pipe.pipeline_layout_, .set_ = set };
}

auto bind_compute(handles::compute_pipeline const &pipe, VkDescriptorSet set, resource_table const & /*table*/)
  -> compute_bind
{
  return bind_compute(pipe, set);
}

auto record_pass(VkCommandBuffer cmd,
  compute_bind const &bind,
  void const *push,
  std::uint32_t push_bytes,
  dispatch groups) -> void
{
  auto const *const bytes = static_cast<std::byte const *>(push);
  std::span<std::byte const> const push_data{ bytes, push_bytes };
  (void)detail::bind_and_push<detail::set_descriptor_backend>(
    nullptr, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bind, push_data);
  vkCmdDispatch(cmd, groups.x_, groups.y_, groups.z_);
}

auto record_pass(VkCommandBuffer cmd,
  compute_bind const &bind,
  void const *push,
  std::uint32_t push_bytes,
  indirect_dispatch groups) -> void
{
  auto const *const bytes = static_cast<std::byte const *>(push);
  std::span<std::byte const> const push_data{ bytes, push_bytes };
  (void)detail::bind_and_push<detail::set_descriptor_backend>(
    nullptr, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bind, push_data);
  vkCmdDispatchIndirect(cmd, groups.buffer_, groups.offset_);
}

auto record_pass(VkCommandBuffer cmd,
  handles::compute_pipeline const &pipe,
  VkDescriptorSet set,
  void const *push,
  std::uint32_t push_bytes,
  dispatch groups) -> void
{
  record_pass(cmd, bind_compute(pipe, set), push, push_bytes, groups);
}

}// namespace vkexec
