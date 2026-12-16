#include "native_memory.hpp"

#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace vkexec::examples {
namespace {

  auto memory_index(VkPhysicalDevice physical, VkMemoryRequirements const &requirements, VkMemoryPropertyFlags required)
    -> vkexec::detail::result<std::uint32_t>
  {
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    std::uint32_t index{};
    for (auto const &type : std::span{ properties.memoryTypes }.first(properties.memoryTypeCount)) {
      if ((requirements.memoryTypeBits & (1U << index)) != 0 && (type.propertyFlags & required) == required) {
        return index;
      }
      ++index;
    }
    return vkexec::detail::fail(std::errc::operation_not_supported, "no compatible Vulkan memory type");
  }

  auto allocate_memory(VkPhysicalDevice physical,
    VkDevice device,
    VkMemoryRequirements const &requirements,
    VkMemoryPropertyFlags required,
    void const *chain,
    VkDeviceMemory &memory) -> vkexec::detail::status
  {
    auto index = memory_index(physical, requirements, required);
    if (!index) { return vkexec::detail::fail(index.error()); }
    VkMemoryAllocateInfo const info{ .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = chain,
      .allocationSize = requirements.size,
      .memoryTypeIndex = *index };
    VkDeviceMemory allocation{ VK_NULL_HANDLE };
    if (auto result = vkAllocateMemory(device, &info, nullptr, &allocation); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkAllocateMemory");
    }
    memory = allocation;
    return {};
  }

}// namespace

allocated_buffer::allocated_buffer(allocated_buffer &&other) noexcept { *this = std::move(other); }

auto allocated_buffer::operator=(allocated_buffer &&other) noexcept -> allocated_buffer &
{
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
    memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
    size_ = std::exchange(other.size_, 0);
    mapped_ = std::exchange(other.mapped_, nullptr);
  }
  return *this;
}

allocated_buffer::~allocated_buffer() { reset(); }

auto allocated_buffer::reset() noexcept -> void
{
  if (mapped_ != nullptr) { vkUnmapMemory(device_, memory_); }
  if (buffer_ != VK_NULL_HANDLE) { vkDestroyBuffer(device_, buffer_, nullptr); }
  if (memory_ != VK_NULL_HANDLE) { vkFreeMemory(device_, memory_, nullptr); }
}

auto allocated_buffer::make(VkPhysicalDevice physical,
  VkDevice device,
  VkDeviceSize bytes,
  VkBufferUsageFlags usage,
  VkMemoryPropertyFlags memory_flags) -> vkexec::detail::result<allocated_buffer>
{
  if (bytes == 0 || bytes > std::numeric_limits<std::size_t>::max()) {
    return vkexec::detail::fail(std::errc::invalid_argument, "buffer size is invalid");
  }
  allocated_buffer buffer;
  buffer.device_ = device;
  buffer.size_ = bytes;
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = bytes;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer handle{ VK_NULL_HANDLE };
  if (auto result = vkCreateBuffer(device, &info, nullptr, &handle); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkCreateBuffer");
  }
  buffer.buffer_ = handle;
  VkMemoryRequirements requirements{};
  vkGetBufferMemoryRequirements(device, handle, &requirements);
  VkMemoryAllocateFlagsInfo flags{};
  flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) { flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; }
  VkMemoryDedicatedAllocateInfo dedicated{};
  dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicated.pNext = flags.flags == 0 ? nullptr : &flags;
  dedicated.buffer = buffer.buffer_;
  VKEXEC_TRY(allocate_memory(physical, device, requirements, memory_flags, &dedicated, buffer.memory_));
  if (auto result = vkBindBufferMemory(device, buffer.buffer_, buffer.memory_, 0); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkBindBufferMemory");
  }
  if ((memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
    void *mapping{ nullptr };
    if (auto result = vkMapMemory(device, buffer.memory_, 0, VK_WHOLE_SIZE, 0, &mapping); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkMapMemory");
    }
    buffer.mapped_ = mapping;
  }
  return buffer;
}

auto allocated_buffer::flush() const -> vkexec::detail::status
{
  VkMappedMemoryRange const range{ .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
    .pNext = nullptr,
    .memory = memory_,
    .offset = 0,
    .size = VK_WHOLE_SIZE };
  if (auto result = vkFlushMappedMemoryRanges(device_, 1, &range); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkFlushMappedMemoryRanges");
  }
  return {};
}

auto allocated_buffer::invalidate() const -> vkexec::detail::status
{
  VkMappedMemoryRange const range{ .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
    .pNext = nullptr,
    .memory = memory_,
    .offset = 0,
    .size = VK_WHOLE_SIZE };
  if (auto result = vkInvalidateMappedMemoryRanges(device_, 1, &range); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkInvalidateMappedMemoryRanges");
  }
  return {};
}

auto make_storage_buffer(VkPhysicalDevice physical, VkDevice device, std::size_t count, float value)
  -> vkexec::detail::result<allocated_buffer>
{
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    return vkexec::detail::fail(std::errc::invalid_argument, "storage buffer size overflow");
  }
  auto buffer = allocated_buffer::make(
    physical, device, count * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (!buffer) { return vkexec::detail::fail(buffer); }
  std::vector<float> const initial(count, value);
  std::memcpy(buffer->mapped().data(), initial.data(), initial.size() * sizeof(float));
  VKEXEC_TRY(buffer->flush());
  return buffer;
}

allocated_image::allocated_image(allocated_image &&other) noexcept { *this = std::move(other); }

auto allocated_image::operator=(allocated_image &&other) noexcept -> allocated_image &
{
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    image_ = std::exchange(other.image_, VK_NULL_HANDLE);
    memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
  }
  return *this;
}

allocated_image::~allocated_image() { reset(); }

auto allocated_image::reset() noexcept -> void
{
  if (image_ != VK_NULL_HANDLE) { vkDestroyImage(device_, image_, nullptr); }
  if (memory_ != VK_NULL_HANDLE) { vkFreeMemory(device_, memory_, nullptr); }
}

auto allocated_image::make(VkPhysicalDevice physical, VkDevice device, VkImageCreateInfo const &info)
  -> vkexec::detail::result<allocated_image>
{
  allocated_image owner;
  owner.device_ = device;
  VkImage handle{ VK_NULL_HANDLE };
  if (auto result = vkCreateImage(device, &info, nullptr, &handle); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkCreateImage");
  }
  owner.image_ = handle;
  VkMemoryRequirements requirements{};
  vkGetImageMemoryRequirements(device, handle, &requirements);
  VkMemoryDedicatedAllocateInfo dedicated{};
  dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicated.image = owner.image_;
  VKEXEC_TRY(
    allocate_memory(physical, device, requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dedicated, owner.memory_));
  if (auto result = vkBindImageMemory(device, owner.image_, owner.memory_, 0); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkBindImageMemory");
  }
  return owner;
}

auto image_2d_info(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) noexcept -> VkImageCreateInfo
{
  return { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    .pNext = nullptr,
    .flags = 0,
    .imageType = VK_IMAGE_TYPE_2D,
    .format = format,
    .extent = { .width = extent.width, .height = extent.height, .depth = 1 },
    .mipLevels = 1,
    .arrayLayers = 1,
    .samples = VK_SAMPLE_COUNT_1_BIT,
    .tiling = VK_IMAGE_TILING_OPTIMAL,
    .usage = usage,
    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    .queueFamilyIndexCount = 0,
    .pQueueFamilyIndices = nullptr,
    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
}

image_view::image_view(image_view &&other) noexcept { *this = std::move(other); }

auto image_view::operator=(image_view &&other) noexcept -> image_view &
{
  if (this != &other) {
    if (view_ != VK_NULL_HANDLE) { vkDestroyImageView(device_, view_, nullptr); }
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    view_ = std::exchange(other.view_, VK_NULL_HANDLE);
  }
  return *this;
}

image_view::~image_view()
{
  if (view_ != VK_NULL_HANDLE) { vkDestroyImageView(device_, view_, nullptr); }
}

auto image_view::make(VkDevice device, VkImage image, VkFormat format, VkImageSubresourceRange range)
  -> vkexec::detail::result<image_view>
{
  image_view owner;
  owner.device_ = device;
  VkImageViewCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  info.image = image;
  info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  info.format = format;
  info.subresourceRange = range;
  VkImageView view{ VK_NULL_HANDLE };
  if (auto result = vkCreateImageView(device, &info, nullptr, &view); result != VK_SUCCESS) {
    return vkexec::detail::fail(result, "vkCreateImageView");
  }
  owner.view_ = view;
  return owner;
}

}// namespace vkexec::examples
