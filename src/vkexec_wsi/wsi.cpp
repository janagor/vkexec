#include <vkexec_wsi/wsi.hpp>

#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/scheduler.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
#include "vkexec/detail/test_vulkan_dispatch.hpp"
#endif

namespace vkexec::wsi {

auto acquire_next_image(scheduler queue, VkSwapchainKHR swapchain, VkSemaphore image_available) noexcept
  -> detail::sender<detail::acquire_request>
{
  return { .state_ = vkexec::detail::scheduler_access::state(queue),
    .request_ = { .swapchain_ = swapchain, .available_ = image_available } };
}

auto present(scheduler queue,
  VkSwapchainKHR swapchain,
  std::uint32_t image_index,
  std::span<VkSemaphore const> wait_semaphores) -> detail::sender<detail::present_request>
{
  // Empty spans may have a null data pointer. Avoid constructing a vector
  // from that iterator pair.
  std::vector<VkSemaphore> waits;
  if (!wait_semaphores.empty()) { waits.assign(wait_semaphores.begin(), wait_semaphores.end()); }
  return { .state_ = vkexec::detail::scheduler_access::state(queue),
    .request_ = { .swapchain_ = swapchain, .index_ = image_index, .waits_ = std::move(waits) } };
}

auto detail::try_acquire(queue_context &context, acquire_request const &request) noexcept -> acquired_image
{
  if (vkexec::detail::context_access::device_lost(context)) { return { .status = VK_ERROR_DEVICE_LOST }; }
  auto *const device = context.device();
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  auto acquire = reinterpret_cast<PFN_vkAcquireNextImageKHR>(vkGetDeviceProcAddr(device, "vkAcquireNextImageKHR"));
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = vkexec::detail::current_test_vulkan_dispatch();
    dispatch && dispatch->device_ == device && dispatch->acquire_next_image_ != nullptr) {
    acquire = dispatch->acquire_next_image_;
  }
#endif
  if (acquire == nullptr) { return { .status = VK_ERROR_EXTENSION_NOT_PRESENT }; }
  acquired_image image;
  image.status = acquire(device, request.swapchain_, 0, request.available_, VK_NULL_HANDLE, &image.image_index);
  vkexec::detail::context_access::observe_result(context, image.status);
  return image;
}

auto detail::call_present(queue_context &context, present_request const &request) -> vkexec::detail::result<VkResult>
{
  if (!std::in_range<std::uint32_t>(request.waits_.size())) {
    return vkexec::detail::fail(std::errc::value_too_large, "too many wait semaphores for one presentation");
  }
  PFN_vkVoidFunction const entry = vkGetDeviceProcAddr(context.device(), "vkQueuePresentKHR");
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  auto present_image = reinterpret_cast<PFN_vkQueuePresentKHR>(entry);
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
  if (auto dispatch = vkexec::detail::current_test_vulkan_dispatch();
    dispatch && vkexec::detail::targets_queue(*dispatch, context.queue()) && dispatch->queue_present_ != nullptr) {
    present_image = dispatch->queue_present_;
  }
#endif
  if (present_image == nullptr) {
    return vkexec::detail::fail(error{ .code_ = make_vk_error_code(VK_ERROR_EXTENSION_NOT_PRESENT), .detail_ = {} });
  }
  VkPresentInfoKHR const info{ .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
    .pNext = nullptr,
    .waitSemaphoreCount = static_cast<std::uint32_t>(request.waits_.size()),
    .pWaitSemaphores = request.waits_.data(),
    .swapchainCount = 1,
    .pSwapchains = &request.swapchain_,
    .pImageIndices = &request.index_,
    .pResults = nullptr };
  VkResult const presented = [&]() -> VkResult {
    auto const lock = context.lock_queue();
    if (vkexec::detail::context_access::device_lost(context)) { return VK_ERROR_DEVICE_LOST; }
    VkResult const value = present_image(context.queue(), &info);
    vkexec::detail::context_access::observe_result(context, value);
    return value;
  }();
  // For a single swapchain the function return is the effective status.
  if (presented == VK_SUCCESS || presented == VK_SUBOPTIMAL_KHR) { return presented; }
  return vkexec::detail::fail(error{ .code_ = make_vk_error_code(presented), .detail_ = {} });
}

}// namespace vkexec::wsi
