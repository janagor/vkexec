#include "vma_allocator.hpp"

#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace vkexec::examples::custom_allocator {

vma_allocator::vma_allocator(vma_allocator &&other) noexcept
  : allocator_(std::exchange(other.allocator_, VK_NULL_HANDLE))
{}

auto vma_allocator::operator=(vma_allocator &&other) noexcept -> vma_allocator &
{
  if (this != &other) {
    if (allocator_ != VK_NULL_HANDLE) { vmaDestroyAllocator(allocator_); }
    allocator_ = std::exchange(other.allocator_, VK_NULL_HANDLE);
  }
  return *this;
}

vma_allocator::~vma_allocator()
{
  if (allocator_ != VK_NULL_HANDLE) { vmaDestroyAllocator(allocator_); }
}

auto vma_allocator::make(VkInstance instance, VkPhysicalDevice physical, VkDevice device, std::uint32_t api_version)
  -> vkexec::detail::result<vma_allocator>
{
  VmaAllocatorCreateInfo info{};
  info.instance = instance;
  info.physicalDevice = physical;
  info.device = device;
  info.vulkanApiVersion = api_version;
  VmaAllocator handle{ VK_NULL_HANDLE };
  if (auto result = vmaCreateAllocator(&info, &handle); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vmaCreateAllocator");
  }
  vma_allocator owner;
  owner.allocator_ = handle;
  return owner;
}

auto vma_allocator::allocate_readback(VkDeviceSize size) const -> vkexec::detail::result<buffer_type>
{
  if (size == 0 || size > std::numeric_limits<std::size_t>::max()) {
    return vkexec::detail::fail(std::errc::invalid_argument, "readback buffer size is invalid");
  }
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = size;
  info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VmaAllocationCreateInfo memory{};
  memory.usage = VMA_MEMORY_USAGE_AUTO;
  memory.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo mapped{};
  VkBuffer handle{ VK_NULL_HANDLE };
  VmaAllocation allocation{ VK_NULL_HANDLE };
  if (auto result = vmaCreateBuffer(allocator_, &info, &memory, &handle, &allocation, &mapped); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vmaCreateBuffer");
  }
  vma_buffer buffer;
  buffer.allocator_ = allocator_;
  buffer.buffer_ = handle;
  buffer.allocation_ = allocation;
  buffer.mapped_ = { static_cast<std::byte const *>(mapped.pMappedData), static_cast<std::size_t>(size) };
  return buffer;
}

vma_buffer::vma_buffer(vma_buffer &&other) noexcept { *this = std::move(other); }

auto vma_buffer::operator=(vma_buffer &&other) noexcept -> vma_buffer &
{
  if (this != &other) {
    reset();
    allocator_ = std::exchange(other.allocator_, VK_NULL_HANDLE);
    buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
    allocation_ = std::exchange(other.allocation_, VK_NULL_HANDLE);
    mapped_ = std::exchange(other.mapped_, {});
  }
  return *this;
}

vma_buffer::~vma_buffer() { reset(); }

auto vma_buffer::reset() noexcept -> void
{
  if (buffer_ != VK_NULL_HANDLE) { vmaDestroyBuffer(allocator_, buffer_, allocation_); }
}

auto vma_buffer::readback() const -> vkexec::detail::result<std::span<std::byte const>>
{
  if (auto result = vmaInvalidateAllocation(allocator_, allocation_, 0, VK_WHOLE_SIZE); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vmaInvalidateAllocation");
  }
  return mapped_;
}

}// namespace vkexec::examples::custom_allocator
