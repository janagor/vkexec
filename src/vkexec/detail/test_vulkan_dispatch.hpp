#ifndef VKEXEC_TEST_VULKAN_DISPATCH_HPP
#define VKEXEC_TEST_VULKAN_DISPATCH_HPP

#include <vkexec/config.hpp>

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>

namespace vkexec::detail {

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
struct test_vulkan_dispatch
{
  VkDevice device_{ VK_NULL_HANDLE };
  std::array<VkQueue, 3> queues_{};
  PFN_vkAllocateCommandBuffers allocate_command_buffers_{ vkAllocateCommandBuffers };
  PFN_vkCmdPipelineBarrier cmd_pipeline_barrier_{ vkCmdPipelineBarrier };
  PFN_vkQueueSubmit queue_submit_{ vkQueueSubmit };
  PFN_vkGetFenceStatus get_fence_status_{ vkGetFenceStatus };
  PFN_vkWaitForFences wait_for_fences_{ vkWaitForFences };
  PFN_vkQueueWaitIdle queue_wait_idle_{ vkQueueWaitIdle };
  PFN_vkEndCommandBuffer end_command_buffer_{ vkEndCommandBuffer };
  PFN_vkQueuePresentKHR queue_present_{ vkQueuePresentKHR };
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
{
  for (VkQueue const candidate : dispatch.queues_) {
    if (candidate != VK_NULL_HANDLE && candidate == queue) { return true; }
  }
  return false;
}
#endif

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

inline auto dispatch_pipeline_barrier(VkDevice device,
  VkCommandBuffer cmd,
  VkPipelineStageFlags source,
  VkPipelineStageFlags destination,
  VkDependencyFlags flags,
  std::uint32_t memory_count,
  VkMemoryBarrier const *memory,
  std::uint32_t buffer_count,
  VkBufferMemoryBarrier const *buffers,
  std::uint32_t image_count,
  VkImageMemoryBarrier const *images) -> void
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device) {
    dispatch->cmd_pipeline_barrier_(
      cmd, source, destination, flags, memory_count, memory, buffer_count, buffers, image_count, images);
    return;
  }
#else
  (void)device;
#endif
  vkCmdPipelineBarrier(
    cmd, source, destination, flags, memory_count, memory, buffer_count, buffers, image_count, images);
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

[[nodiscard]] inline auto dispatch_queue_present(VkQueue queue, VkPresentInfoKHR const *info) -> VkResult
{
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = current_test_vulkan_dispatch(); dispatch && targets_queue(*dispatch, queue)) {
    return dispatch->queue_present_(queue, info);
  }
#endif
  return vkQueuePresentKHR(queue, info);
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
