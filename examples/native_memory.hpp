#ifndef VKEXEC_EXAMPLES_NATIVE_MEMORY_HPP
#define VKEXEC_EXAMPLES_NATIVE_MEMORY_HPP

#include <vkexec/detail/result.hpp>

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace vkexec::examples {

// Example and test ownership for dedicated Vulkan allocations. All GPU work
// referencing these objects must finish before they are destroyed.
class allocated_buffer
{
public:
  allocated_buffer() = default;
  allocated_buffer(allocated_buffer const &) = delete;
  auto operator=(allocated_buffer const &) -> allocated_buffer & = delete;
  allocated_buffer(allocated_buffer &&other) noexcept;
  auto operator=(allocated_buffer &&other) noexcept -> allocated_buffer &;
  ~allocated_buffer();

  [[nodiscard]] static auto make(VkPhysicalDevice physical,
    VkDevice device,
    VkDeviceSize bytes,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags memory_flags) -> vkexec::detail::result<allocated_buffer>;

  [[nodiscard]] auto handle() const noexcept -> VkBuffer { return buffer_; }
  [[nodiscard]] auto byte_size() const noexcept -> VkDeviceSize { return size_; }
  [[nodiscard]] auto mapped() const noexcept -> std::span<std::byte>
  {
    return mapped_ == nullptr ? std::span<std::byte>{}
                              : std::span{ static_cast<std::byte *>(mapped_), static_cast<std::size_t>(size_) };
  }
  // The float storage helper initializes these values before access.
  [[nodiscard]] auto float_values() noexcept -> std::span<float>
  { return { static_cast<float *>(mapped_), static_cast<std::size_t>(size_ / sizeof(float)) }; }

  [[nodiscard]] auto flush() const -> vkexec::detail::status;
  [[nodiscard]] auto invalidate() const -> vkexec::detail::status;

private:
  auto reset() noexcept -> void;
  VkDevice device_{ VK_NULL_HANDLE };
  VkBuffer buffer_{ VK_NULL_HANDLE };
  VkDeviceMemory memory_{ VK_NULL_HANDLE };
  VkDeviceSize size_{};
  void *mapped_{ nullptr };
};

[[nodiscard]] auto make_storage_buffer(VkPhysicalDevice physical, VkDevice device, std::size_t count, float value)
  -> vkexec::detail::result<allocated_buffer>;

class allocated_image
{
public:
  allocated_image() = default;
  allocated_image(allocated_image const &) = delete;
  auto operator=(allocated_image const &) -> allocated_image & = delete;
  allocated_image(allocated_image &&other) noexcept;
  auto operator=(allocated_image &&other) noexcept -> allocated_image &;
  ~allocated_image();

  [[nodiscard]] static auto make(VkPhysicalDevice physical, VkDevice device, VkImageCreateInfo const &info)
    -> vkexec::detail::result<allocated_image>;
  [[nodiscard]] auto handle() const noexcept -> VkImage { return image_; }

private:
  auto reset() noexcept -> void;
  VkDevice device_{ VK_NULL_HANDLE };
  VkImage image_{ VK_NULL_HANDLE };
  VkDeviceMemory memory_{ VK_NULL_HANDLE };
};

[[nodiscard]] auto image_2d_info(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) noexcept
  -> VkImageCreateInfo;

class image_view
{
public:
  image_view() = default;
  image_view(image_view const &) = delete;
  auto operator=(image_view const &) -> image_view & = delete;
  image_view(image_view &&other) noexcept;
  auto operator=(image_view &&other) noexcept -> image_view &;
  ~image_view();

  [[nodiscard]] static auto make(VkDevice device, VkImage image, VkFormat format, VkImageSubresourceRange range)
    -> vkexec::detail::result<image_view>;
  [[nodiscard]] auto handle() const noexcept -> VkImageView { return view_; }

private:
  VkDevice device_{ VK_NULL_HANDLE };
  VkImageView view_{ VK_NULL_HANDLE };
};

[[nodiscard]] constexpr auto whole_mip(VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept
  -> VkImageSubresourceRange
{ return { .aspectMask = aspect, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1 }; }

}// namespace vkexec::examples

#endif
