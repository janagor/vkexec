#ifndef VKEXEC_DETAIL_RESOURCE_BARRIER_COALESCING_HPP
#define VKEXEC_DETAIL_RESOURCE_BARRIER_COALESCING_HPP

#include <vkexec/barrier_params.hpp>
#include <vkexec/detail/resource_ranges.hpp>

#include <cstddef>
#include <vector>

namespace vkexec::detail {

template<class Barrier>
[[nodiscard]] constexpr auto same_barrier_scope(Barrier const &lhs, Barrier const &rhs) noexcept -> bool
{
  return lhs.src_stage_ == rhs.src_stage_ && lhs.dst_stage_ == rhs.dst_stage_ && lhs.src_access_ == rhs.src_access_
         && lhs.dst_access_ == rhs.dst_access_ && lhs.src_queue_family_ == rhs.src_queue_family_
         && lhs.dst_queue_family_ == rhs.dst_queue_family_;
}

[[nodiscard]] inline auto merge_barriers(buffer_barrier_params &lhs, buffer_barrier_params const &rhs) -> bool
{
  // Ownership transfers retain the exact range shared by their release/acquire pair.
  if (lhs.buffer_ != rhs.buffer_ || lhs.src_queue_family_ != lhs.dst_queue_family_ || !same_barrier_scope(lhs, rhs)) {
    return false;
  }
  auto const left = normalize(buffer_use{ .offset_ = lhs.offset_, .size_ = lhs.size_ });
  auto const right = normalize(buffer_use{ .offset_ = rhs.offset_, .size_ = rhs.size_ });
  if (!left || !right || !adjacent(*left, *right)) { return false; }
  auto const combined = interval_union(*left, *right);
  lhs.offset_ = combined.begin_;
  lhs.size_ = region_size(combined);
  return true;
}

[[nodiscard]] inline auto merge_barriers(image_barrier_params &lhs, image_barrier_params const &rhs) -> bool
{
  if (lhs.image_ != rhs.image_ || lhs.old_layout_ != rhs.old_layout_ || lhs.new_layout_ != rhs.new_layout_
      || lhs.src_queue_family_ != lhs.dst_queue_family_ || !same_barrier_scope(lhs, rhs)) {
    return false;
  }
  auto const left = normalize(lhs.range_);
  auto const right = normalize(rhs.range_);
  if (!left || !right) { return false; }
  auto const combined = merge_compatible(*left, *right);
  if (!combined) { return false; }
  lhs.range_ = subresource_range(*combined);
  return true;
}

template<class Barrier> auto coalesce_barriers(std::vector<Barrier> &barriers) -> void
{
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t left{}; left < barriers.size(); ++left) {
      for (std::size_t right = left + 1; right < barriers.size();) {
        if (merge_barriers(barriers.at(left), barriers.at(right))) {
          barriers.erase(barriers.begin() + static_cast<std::ptrdiff_t>(right));
          changed = true;
        } else {
          ++right;
        }
      }
    }
  }
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_BARRIER_COALESCING_HPP
