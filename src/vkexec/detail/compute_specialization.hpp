#ifndef VKEXEC_DETAIL_COMPUTE_SPECIALIZATION_HPP
#define VKEXEC_DETAIL_COMPUTE_SPECIALIZATION_HPP

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vkexec::detail {

struct uint32_specialization
{
  std::vector<VkSpecializationMapEntry> entries_;
  VkSpecializationInfo info_{};

  [[nodiscard]] auto get() const noexcept -> VkSpecializationInfo const *
  { return entries_.empty() ? nullptr : &info_; }
};

[[nodiscard]] inline auto make_uint32_specialization(std::span<std::uint32_t const> values) -> uint32_specialization
{
  uint32_specialization specialization{};
  specialization.entries_.resize(values.size());
  for (std::size_t index = 0; index < values.size(); ++index) {
    specialization.entries_.at(index).constantID = static_cast<std::uint32_t>(index);
    specialization.entries_.at(index).offset = static_cast<std::uint32_t>(index * sizeof(std::uint32_t));
    specialization.entries_.at(index).size = sizeof(std::uint32_t);
  }
  if (!values.empty()) {
    specialization.info_.mapEntryCount = static_cast<std::uint32_t>(specialization.entries_.size());
    specialization.info_.pMapEntries = specialization.entries_.data();
    specialization.info_.dataSize = values.size_bytes();
    specialization.info_.pData = values.data();
  }
  return specialization;
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_COMPUTE_SPECIALIZATION_HPP
