#ifndef VKEXEC_TEST_RECORDING_BUFFER_HPP
#define VKEXEC_TEST_RECORDING_BUFFER_HPP
#include <cstdint>
#include <memory>
#include <span>
#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>
#include <vulkan/vulkan_core.h>

namespace vkexec::test {
//! Small native fixture shared by recording tests and benchmarks.
struct recording_buffer
{
  VkDevice device_{};
  VkBuffer buffer_{};
  VkDeviceMemory memory_{};
  static constexpr VkDeviceSize byte_size = 64;
  recording_buffer() = default;
  recording_buffer(recording_buffer const &) = delete;
  auto operator=(recording_buffer const &) -> recording_buffer & = delete;
  recording_buffer(recording_buffer &&) = delete;
  auto operator=(recording_buffer &&) -> recording_buffer & = delete;
  ~recording_buffer()
  {
    if (buffer_ != VK_NULL_HANDLE) { vkDestroyBuffer(device_, buffer_, nullptr); }
    if (memory_ != VK_NULL_HANDLE) { vkFreeMemory(device_, memory_, nullptr); }
  }
  [[nodiscard]] static auto make(VkPhysicalDevice physical, VkDevice device, VkMemoryPropertyFlags required_memory = 0)
    -> vkexec::detail::result<std::unique_ptr<recording_buffer>>
  {
    auto resource = std::make_unique<recording_buffer>();
    resource->device_ = device;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = byte_size;
    info.usage = VkBufferUsageFlags{ VK_BUFFER_USAGE_TRANSFER_SRC_BIT }
                 | VkBufferUsageFlags{ VK_BUFFER_USAGE_TRANSFER_DST_BIT }
                 | VkBufferUsageFlags{ VK_BUFFER_USAGE_STORAGE_BUFFER_BIT }
                 | VkBufferUsageFlags{ VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT };
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &resource->buffer_) != VK_SUCCESS) {
      return vkexec::detail::fail(std::errc::io_error, "recording fixture buffer allocation failed");
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, resource->buffer_, &requirements);
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    std::uint32_t memory_index{};
    for (auto const &memory_type : std::span{ properties.memoryTypes }.first(properties.memoryTypeCount)) {
      auto const index = memory_index++;
      if ((requirements.memoryTypeBits & (1U << index)) == 0
          || (memory_type.propertyFlags & required_memory) != required_memory) {
        continue;
      }
      VkMemoryAllocateInfo allocation{};
      allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      allocation.allocationSize = requirements.size;
      allocation.memoryTypeIndex = index;
      if (vkAllocateMemory(device, &allocation, nullptr, &resource->memory_) != VK_SUCCESS) {
        return vkexec::detail::fail(std::errc::io_error, "recording fixture memory allocation failed");
      }
      if (vkBindBufferMemory(device, resource->buffer_, resource->memory_, 0) != VK_SUCCESS) {
        return vkexec::detail::fail(std::errc::io_error, "recording fixture buffer binding failed");
      }
      return resource;
    }
    return vkexec::detail::fail(std::errc::operation_not_supported, "no buffer memory type");
  }
};
}// namespace vkexec::test
#endif
