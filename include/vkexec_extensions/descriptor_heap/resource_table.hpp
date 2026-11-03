#ifndef VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_RESOURCE_TABLE_HPP
#define VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_RESOURCE_TABLE_HPP

//! \file
//! Descriptor-heap lowering state for core `resource_table` values.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace vkexec {

struct heap_index_binding
{
  std::uint32_t slot_{ 0 };
  std::uint32_t index_{ 0 };
};

//! Logical resource slot to physical descriptor-heap index mapping.
class heap_index_map
{
public:
  heap_index_map() = default;
  explicit heap_index_map(std::vector<heap_index_binding> entries) : entries_(std::move(entries)) {}

  [[nodiscard]] auto entries() const noexcept -> std::span<heap_index_binding const> { return entries_; }
  [[nodiscard]] auto size() const noexcept -> std::size_t { return entries_.size(); }
  [[nodiscard]] auto index_for(std::uint32_t slot) const noexcept -> std::optional<std::uint32_t>;

private:
  std::vector<heap_index_binding> entries_;
};

//! Extension-only state needed to lower resource tables into mapped heap slots.
struct heap_table_lower_env
{
  std::span<std::byte> resource_heap_bytes_;
  std::span<std::byte> sampler_heap_bytes_;
  std::size_t buffer_descriptor_size_{ 0 };
  std::size_t image_descriptor_size_{ 0 };
  std::size_t descriptor_stride_{ 0 };
  std::size_t sampler_descriptor_size_{ 0 };
  std::size_t sampler_descriptor_stride_{ 0 };
  //! Physical indices for non-sampler entries, in table order with samplers removed.
  std::span<std::uint32_t const> indices_;
  //! Physical indices for sampler entries, in table order with other kinds removed.
  std::span<std::uint32_t const> sampler_indices_;
  //! Create infos for image entries, in table order with non-images removed.
  std::span<VkImageViewCreateInfo const> image_view_infos_;
  //! Create infos for sampler entries, in table order with other kinds removed.
  std::span<VkSamplerCreateInfo const> sampler_infos_;
};

}// namespace vkexec

#endif// VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_RESOURCE_TABLE_HPP
