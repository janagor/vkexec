#ifndef VKEXEC_TEST_VULKAN_DISPATCH_HPP
#define VKEXEC_TEST_VULKAN_DISPATCH_HPP

#include <vkexec/config.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

namespace vkexec::detail {

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
struct test_vulkan_dispatch
{
  VkDevice device_{ VK_NULL_HANDLE };
  std::array<VkQueue, 3> queues_{};
  PFN_vkCreateCommandPool create_command_pool_{ vkCreateCommandPool };
  PFN_vkAllocateCommandBuffers allocate_command_buffers_{ vkAllocateCommandBuffers };
  PFN_vkQueueSubmit queue_submit_{ vkQueueSubmit };
  PFN_vkGetFenceStatus get_fence_status_{ vkGetFenceStatus };
  PFN_vkWaitForFences wait_for_fences_{ vkWaitForFences };
  PFN_vkQueueWaitIdle queue_wait_idle_{ vkQueueWaitIdle };
  PFN_vkEndCommandBuffer end_command_buffer_{ vkEndCommandBuffer };
#if VKEXEC_HAS_EXCEPTIONS
  bool (*fail_enqueue_)() = nullptr;
  bool (*fail_completion_poll_)() = nullptr;
#endif
};

// Only one dispatch installation may be active per process. Tests using this
// seam must not overlap. Each caller retains a snapshot until its Vulkan call
// returns, even when a test uninstalls the active configuration.
auto set_test_vulkan_dispatch(test_vulkan_dispatch const *dispatch) -> void;
[[nodiscard]] auto current_test_vulkan_dispatch() noexcept -> std::shared_ptr<test_vulkan_dispatch const>;
[[nodiscard]] inline auto targets_queue(test_vulkan_dispatch const &dispatch, VkQueue queue) noexcept -> bool
{ return queue != VK_NULL_HANDLE && std::ranges::find(dispatch.queues_, queue) != dispatch.queues_.end(); }
#endif

[[nodiscard]] inline auto
  dispatch_create_command_pool(VkDevice device, VkCommandPoolCreateInfo const *info, VkCommandPool *pool) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    return dispatch->create_command_pool_(device, info, nullptr, pool);
  }
#endif
  return vkCreateCommandPool(device, info, nullptr, pool);
}

[[nodiscard]] inline auto dispatch_allocate_command_buffers(VkDevice device,
  VkCommandBufferAllocateInfo const *info,
  VkCommandBuffer *commands) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    return dispatch->allocate_command_buffers_(device, info, commands);
  }
#endif
  return vkAllocateCommandBuffers(device, info, commands);
}

[[nodiscard]] inline auto
  dispatch_queue_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo const *submits, VkFence fence) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && targets_queue(*dispatch, queue)) {
    return dispatch->queue_submit_(queue, count, submits, fence);
  }
#endif
  return vkQueueSubmit(queue, count, submits, fence);
}

[[nodiscard]] inline auto dispatch_end_command_buffer(VkDevice device, VkCommandBuffer command_buffer) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    return dispatch->end_command_buffer_(command_buffer);
  }
#else
  (void)device;
#endif
  return vkEndCommandBuffer(command_buffer);
}

[[nodiscard]] inline auto dispatch_get_fence_status(VkDevice device, VkFence fence) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    return dispatch->get_fence_status_(device, fence);
  }
#endif
  return vkGetFenceStatus(device, fence);
}

[[nodiscard]] inline auto dispatch_wait_for_fences(VkDevice device,
  std::uint32_t count,
  VkFence const *fences,
  VkBool32 wait_all,
  std::uint64_t timeout) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    return dispatch->wait_for_fences_(device, count, fences, wait_all, timeout);
  }
#endif
  return vkWaitForFences(device, count, fences, wait_all, timeout);
}

[[nodiscard]] inline auto dispatch_queue_wait_idle(VkQueue queue) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && targets_queue(*dispatch, queue)) {
    return dispatch->queue_wait_idle_(queue);
  }
#endif
  return vkQueueWaitIdle(queue);
}

}// namespace vkexec::detail

#endif// VKEXEC_TEST_VULKAN_DISPATCH_HPP
