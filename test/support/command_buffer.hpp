#ifndef VKEXEC_TEST_COMMAND_BUFFER_HPP
#define VKEXEC_TEST_COMMAND_BUFFER_HPP

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <utility>

namespace vkexec::test {

// Owns one caller-created pool and command buffer. The caller waits for any
// submission before destroying this object.
struct command_buffer
{
  VkDevice device_;
  VkCommandPool pool_{ VK_NULL_HANDLE };
  VkCommandBuffer cmd_{ VK_NULL_HANDLE };

  explicit command_buffer(VkDevice device) noexcept : device_(device) {}
  command_buffer(command_buffer const &) = delete;
  auto operator=(command_buffer const &) -> command_buffer & = delete;
  command_buffer(command_buffer &&other) noexcept
    : device_(other.device_), pool_(std::exchange(other.pool_, VK_NULL_HANDLE)), cmd_(other.cmd_)
  {}
  auto operator=(command_buffer &&) -> command_buffer & = delete;
  ~command_buffer() { release(); }

  auto create_pool(std::uint32_t family) -> VkResult
  {
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    return vkCreateCommandPool(device_, &pool_info, nullptr, &pool_);
  }

  auto begin_recording() -> VkResult
  {
    VkCommandBufferAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocation.commandPool = pool_;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocation.commandBufferCount = 1;
    if (auto result = vkAllocateCommandBuffers(device_, &allocation, &cmd_); result != VK_SUCCESS) { return result; }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(cmd_, &begin_info);
  }

  auto begin(std::uint32_t family) -> VkResult
  {
    if (auto result = create_pool(family); result != VK_SUCCESS) { return result; }
    return begin_recording();
  }

  // The caller has waited for retirement before recycling this buffer.
  auto recycle() -> VkResult
  {
    vkFreeCommandBuffers(device_, pool_, 1, &cmd_);
    cmd_ = VK_NULL_HANDLE;
    return vkResetCommandPool(device_, pool_, 0);
  }

  auto release() noexcept -> void
  {
    if (pool_ != VK_NULL_HANDLE) { vkDestroyCommandPool(device_, std::exchange(pool_, VK_NULL_HANDLE), nullptr); }
  }
};

}// namespace vkexec::test

#endif// VKEXEC_TEST_COMMAND_BUFFER_HPP
