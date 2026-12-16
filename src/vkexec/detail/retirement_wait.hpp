#ifndef VKEXEC_DETAIL_RETIREMENT_WAIT_HPP
#define VKEXEC_DETAIL_RETIREMENT_WAIT_HPP

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <exception>

namespace vkexec::detail {

// A wait error is not proof of retirement. Retry the real wait on the
// exceptional path before releasing Vulkan resources. Persistent failures
// leave retirement unknown.
inline constexpr std::uint32_t retirement_wait_attempts = 3;

[[nodiscard]] inline auto wait_for_retirement(VkDevice device,
  VkSemaphoreWaitInfo const &info,
  PFN_vkWaitSemaphores wait = vkWaitSemaphores) noexcept -> VkResult
{
  VkResult first_failure = VK_SUCCESS;
  for (std::uint32_t attempt = 0; attempt < retirement_wait_attempts; ++attempt) {
    VkResult const result = wait(device, &info, UINT64_MAX);
    if (result == VK_ERROR_DEVICE_LOST) { return result; }
    if (result == VK_SUCCESS) { return first_failure; }
    if (first_failure == VK_SUCCESS) { first_failure = result; }
  }
  std::terminate();
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RETIREMENT_WAIT_HPP
