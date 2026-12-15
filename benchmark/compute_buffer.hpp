#ifndef VKEXEC_BENCHMARK_COMPUTE_BUFFER_HPP
#define VKEXEC_BENCHMARK_COMPUTE_BUFFER_HPP
#include <cstdint>
#include <memory>
#include <span>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan_core.h>

namespace vkexec::bench {
//! Host-visible storage for compute comparison workloads.
struct compute_buffer
{
  VkDevice device_{};
  VkBuffer buffer_{};
  VkDeviceMemory memory_{};
  compute_buffer() = default;
  compute_buffer(compute_buffer const &) = delete;
  auto operator=(compute_buffer const &) -> compute_buffer & = delete;
  compute_buffer(compute_buffer &&) = delete;
  auto operator=(compute_buffer &&) -> compute_buffer & = delete;
  ~compute_buffer()
  {
    if (buffer_ != VK_NULL_HANDLE) { vkDestroyBuffer(device_, buffer_, nullptr); }
    if (memory_ != VK_NULL_HANDLE) { vkFreeMemory(device_, memory_, nullptr); }
  }
  [[nodiscard]] static auto make(VkPhysicalDevice physical, VkDevice device, VkDeviceSize requested_size)
    -> result<std::unique_ptr<compute_buffer>>
  {
    constexpr auto required_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto resource = std::make_unique<compute_buffer>();
    resource->device_ = device;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = requested_size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &resource->buffer_) != VK_SUCCESS) {
      return fail(std::errc::io_error, "compute benchmark buffer allocation failed");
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
        return fail(std::errc::io_error, "compute benchmark memory allocation failed");
      }
      if (vkBindBufferMemory(device, resource->buffer_, resource->memory_, 0) != VK_SUCCESS) {
        return fail(std::errc::io_error, "compute benchmark buffer binding failed");
      }
      return resource;
    }
    return fail(std::errc::operation_not_supported, "no buffer memory type");
  }
};
}// namespace vkexec::bench
#endif
