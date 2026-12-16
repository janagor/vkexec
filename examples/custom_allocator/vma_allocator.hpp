#ifndef VKEXEC_EXAMPLES_VMA_ALLOCATOR_HPP
#define VKEXEC_EXAMPLES_VMA_ALLOCATOR_HPP

#include <vkexec/detail/result.hpp>

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace vkexec::examples::custom_allocator {

class vma_buffer
{
public:
  vma_buffer() = default;
  vma_buffer(vma_buffer const &) = delete;
  auto operator=(vma_buffer const &) -> vma_buffer & = delete;
  vma_buffer(vma_buffer &&other) noexcept;
  auto operator=(vma_buffer &&other) noexcept -> vma_buffer &;
  ~vma_buffer();

  [[nodiscard]] auto handle() const noexcept -> VkBuffer { return buffer_; }
  [[nodiscard]] auto readback() const -> vkexec::detail::result<std::span<std::byte const>>;

private:
  friend class vma_allocator;
  auto reset() noexcept -> void;
  VmaAllocator allocator_{ VK_NULL_HANDLE };
  VkBuffer buffer_{ VK_NULL_HANDLE };
  VmaAllocation allocation_{ VK_NULL_HANDLE };
  std::span<std::byte const> mapped_;
};

class vma_allocator
{
public:
  using buffer_type = vma_buffer;

  vma_allocator() = default;
  vma_allocator(vma_allocator const &) = delete;
  auto operator=(vma_allocator const &) -> vma_allocator & = delete;
  vma_allocator(vma_allocator &&other) noexcept;
  auto operator=(vma_allocator &&other) noexcept -> vma_allocator &;
  ~vma_allocator();

  [[nodiscard]] static auto
    make(VkInstance instance, VkPhysicalDevice physical, VkDevice device, std::uint32_t api_version)
      -> vkexec::detail::result<vma_allocator>;

  [[nodiscard]] auto allocate_readback(VkDeviceSize size) const -> vkexec::detail::result<buffer_type>;

private:
  VmaAllocator allocator_{ VK_NULL_HANDLE };
};

}// namespace vkexec::examples::custom_allocator

#endif
