#ifndef VKEXEC_TEST_VULKAN_SEMAPHORE_HPP
#define VKEXEC_TEST_VULKAN_SEMAPHORE_HPP

#include <catch2/catch_test_macros.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>

namespace vkexec::test {

// Keeps a caller-owned semaphore alive across test operations.
class vulkan_semaphore
{
public:
  explicit vulkan_semaphore(VkDevice device, VkSemaphoreType kind = VK_SEMAPHORE_TYPE_TIMELINE) : device_(device)
  {
    VkSemaphoreTypeCreateInfo const type{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .pNext = nullptr, .semaphoreType = kind, .initialValue = 0
    };
    VkSemaphoreCreateInfo const info{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type, .flags = 0 };
    REQUIRE(vkCreateSemaphore(device_, &info, nullptr, &semaphore_) == VK_SUCCESS);
  }

  vulkan_semaphore(vulkan_semaphore const &) = delete;
  auto operator=(vulkan_semaphore const &) -> vulkan_semaphore & = delete;
  vulkan_semaphore(vulkan_semaphore &&) = delete;
  auto operator=(vulkan_semaphore &&) -> vulkan_semaphore & = delete;
  ~vulkan_semaphore() { vkDestroySemaphore(device_, semaphore_, nullptr); }

  [[nodiscard]] auto get() const noexcept -> VkSemaphore { return semaphore_; }

  [[nodiscard]] auto signal(std::uint64_t value) const noexcept -> VkResult
  {
    VkSemaphoreSignalInfo const info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .pNext = nullptr, .semaphore = semaphore_, .value = value
    };
    return vkSignalSemaphore(device_, &info);
  }

private:
  VkDevice device_;
  VkSemaphore semaphore_{ VK_NULL_HANDLE };
};

}// namespace vkexec::test

#endif// VKEXEC_TEST_VULKAN_SEMAPHORE_HPP
