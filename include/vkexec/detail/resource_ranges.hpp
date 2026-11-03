#ifndef VKEXEC_DETAIL_RESOURCE_RANGES_HPP
#define VKEXEC_DETAIL_RESOURCE_RANGES_HPP

#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace vkexec::detail {

//! Half-open interval; an absent end denotes the end of the resource dimension.
template<class Index> struct resource_interval
{
  Index begin_{};
  std::optional<Index> end_;

  [[nodiscard]] auto operator==(resource_interval const &) const -> bool = default;
};

using buffer_range = resource_interval<VkDeviceSize>;
using subresource_interval = resource_interval<std::uint32_t>;

[[nodiscard]] inline auto normalize(buffer_use const &use) -> result<buffer_range>
{
  if (use.size_ == 0 || use.offset_ == std::numeric_limits<VkDeviceSize>::max()
      || (use.size_ != VK_WHOLE_SIZE && use.size_ > std::numeric_limits<VkDeviceSize>::max() - use.offset_)) {
    return fail(errc::invalid_argument, "invalid graph buffer range");
  }
  return buffer_range{ .begin_ = use.offset_,
    .end_ = use.size_ == VK_WHOLE_SIZE ? std::nullopt : std::optional{ use.offset_ + use.size_ } };
}

template<class Index>
[[nodiscard]] constexpr auto overlaps(resource_interval<Index> lhs, resource_interval<Index> rhs) noexcept -> bool
{ return (!lhs.end_ || rhs.begin_ < *lhs.end_) && (!rhs.end_ || lhs.begin_ < *rhs.end_); }

template<class Index>
[[nodiscard]] constexpr auto intersection_end(std::optional<Index> lhs, std::optional<Index> rhs) noexcept
  -> std::optional<Index>
{
  if (!lhs) { return rhs; }
  if (!rhs) { return lhs; }
  return std::min(*lhs, *rhs);
}

template<class Index>
[[nodiscard]] constexpr auto intersection(resource_interval<Index> lhs, resource_interval<Index> rhs) noexcept
  -> std::optional<resource_interval<Index>>
{
  if (!overlaps(lhs, rhs)) { return std::nullopt; }
  return resource_interval<Index>{ .begin_ = std::max(lhs.begin_, rhs.begin_),
    .end_ = intersection_end(lhs.end_, rhs.end_) };
}

template<class Index>
[[nodiscard]] constexpr auto contains(resource_interval<Index> outer, resource_interval<Index> inner) noexcept -> bool
{ return outer.begin_ <= inner.begin_ && (!outer.end_ || (inner.end_ && *inner.end_ <= *outer.end_)); }

template<class Index>
[[nodiscard]] constexpr auto split(resource_interval<Index> range, Index position) noexcept
  -> std::optional<std::pair<resource_interval<Index>, resource_interval<Index>>>
{
  if (position <= range.begin_ || (range.end_ && position >= *range.end_)) { return std::nullopt; }
  return std::pair{ resource_interval<Index>{ .begin_ = range.begin_, .end_ = position },
    resource_interval<Index>{ .begin_ = position, .end_ = range.end_ } };
}

//! A finite cut of an open interval leaves a symbolic remainder whose nonempty length is unprovable.
template<class Index>
[[nodiscard]] constexpr auto ambiguous_open_remainder(resource_interval<Index> range, Index cut) noexcept -> bool
{ return !range.end_ && cut > range.begin_; }

//! An open uncovered gap past already-tracked coverage cannot prove a nonempty symbolic suffix.
template<class Index>
[[nodiscard]] constexpr auto ambiguous_open_uncovered(resource_interval<Index> gap, bool extending_tracked) noexcept
  -> bool
{ return extending_tracked && !gap.end_; }

template<class Index>
[[nodiscard]] constexpr auto adjacent(resource_interval<Index> lhs, resource_interval<Index> rhs) noexcept -> bool
{ return (lhs.end_ && *lhs.end_ == rhs.begin_) || (rhs.end_ && *rhs.end_ == lhs.begin_); }

[[nodiscard]] constexpr auto region_size(buffer_range range) noexcept -> VkDeviceSize
{ return range.end_ ? *range.end_ - range.begin_ : VK_WHOLE_SIZE; }

//! Depth and stencil may form one indivisible aspect group for coupled layouts.
struct image_region
{
  VkImageAspectFlags aspects_{};
  subresource_interval mips_;
  subresource_interval layers_;

  [[nodiscard]] auto operator==(image_region const &) const -> bool = default;
};

//! Open mip or layer ends are ambiguous only against tracked coverage that shares aspects and the other dimension.
[[nodiscard]] constexpr auto ambiguous_open_uncovered(image_region const &gap, image_region const &tracked) noexcept
  -> bool
{
  if ((gap.aspects_ & tracked.aspects_) == 0) { return false; }
  if (!gap.mips_.end_ && overlaps(gap.layers_, tracked.layers_)) { return true; }
  if (!gap.layers_.end_ && overlaps(gap.mips_, tracked.mips_)) { return true; }
  return false;
}

[[nodiscard]] inline auto normalize_subresources(std::uint32_t begin, std::uint32_t count, std::uint32_t remaining)
  -> result<subresource_interval>
{
  if (count == 0 || begin == std::numeric_limits<std::uint32_t>::max()
      || (count != remaining && count > std::numeric_limits<std::uint32_t>::max() - begin)) {
    return fail(errc::invalid_argument, "invalid graph image subresource interval");
  }
  return subresource_interval{ .begin_ = begin,
    .end_ = count == remaining ? std::nullopt : std::optional{ begin + count } };
}

[[nodiscard]] inline auto normalize(VkImageSubresourceRange range) -> result<image_region>
{
  constexpr VkImageAspectFlags depth_stencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  if (range.aspectMask == 0) { return fail(errc::invalid_argument, "empty graph image aspect mask"); }
  if (range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT && (range.aspectMask & ~depth_stencil) != 0) {
    return fail(
      errc::unsupported, "graph images support color or depth/stencil aspects; plane aspects are unsupported");
  }
  VKEXEC_TRY_ASSIGN(mips, normalize_subresources(range.baseMipLevel, range.levelCount, VK_REMAINING_MIP_LEVELS));
  VKEXEC_TRY_ASSIGN(layers, normalize_subresources(range.baseArrayLayer, range.layerCount, VK_REMAINING_ARRAY_LAYERS));
  return image_region{ .aspects_ = range.aspectMask, .mips_ = mips, .layers_ = layers };
}

[[nodiscard]] constexpr auto overlaps(image_region const &lhs, image_region const &rhs) noexcept -> bool
{ return (lhs.aspects_ & rhs.aspects_) != 0 && overlaps(lhs.mips_, rhs.mips_) && overlaps(lhs.layers_, rhs.layers_); }

[[nodiscard]] constexpr auto intersection(image_region const &lhs, image_region const &rhs) noexcept
  -> std::optional<image_region>
{
  auto const mips = intersection(lhs.mips_, rhs.mips_);
  auto const layers = intersection(lhs.layers_, rhs.layers_);
  if ((lhs.aspects_ & rhs.aspects_) == 0 || !mips || !layers) { return std::nullopt; }
  return image_region{ .aspects_ = lhs.aspects_ & rhs.aspects_, .mips_ = *mips, .layers_ = *layers };
}

[[nodiscard]] constexpr auto subresource_range(image_region const &region) noexcept -> VkImageSubresourceRange
{
  return { .aspectMask = region.aspects_,
    .baseMipLevel = region.mips_.begin_,
    .levelCount = region.mips_.end_ ? *region.mips_.end_ - region.mips_.begin_ : VK_REMAINING_MIP_LEVELS,
    .baseArrayLayer = region.layers_.begin_,
    .layerCount = region.layers_.end_ ? *region.layers_.end_ - region.layers_.begin_ : VK_REMAINING_ARRAY_LAYERS };
}

//! Subtracts a rectangle, preserving any aspects outside the intersection.
[[nodiscard]] inline auto subtract(image_region const &region, image_region const &removed) -> std::vector<image_region>
{
  auto const common = intersection(region, removed);
  if (!common) { return { region }; }
  std::vector<image_region> pieces;
  if (auto const aspects = region.aspects_ & ~common->aspects_; aspects != 0) {
    pieces.push_back(image_region{ .aspects_ = aspects, .mips_ = region.mips_, .layers_ = region.layers_ });
  }
  auto const append = [&](subresource_interval mips, subresource_interval layers) -> void {
    pieces.push_back(image_region{ .aspects_ = common->aspects_, .mips_ = mips, .layers_ = layers });
  };
  if (region.mips_.begin_ < common->mips_.begin_) {
    append({ .begin_ = region.mips_.begin_, .end_ = common->mips_.begin_ }, region.layers_);
  }
  if (common->mips_.end_ && common->mips_.end_ != region.mips_.end_) {
    append({ .begin_ = *common->mips_.end_, .end_ = region.mips_.end_ }, region.layers_);
  }
  if (region.layers_.begin_ < common->layers_.begin_) {
    append(common->mips_, { .begin_ = region.layers_.begin_, .end_ = common->layers_.begin_ });
  }
  if (common->layers_.end_ && common->layers_.end_ != region.layers_.end_) {
    append(common->mips_, { .begin_ = *common->layers_.end_, .end_ = region.layers_.end_ });
  }
  return pieces;
}

template<class Index>
[[nodiscard]] constexpr auto interval_union(resource_interval<Index> lhs, resource_interval<Index> rhs) noexcept
  -> resource_interval<Index>
{
  return { .begin_ = std::min(lhs.begin_, rhs.begin_),
    .end_ = !lhs.end_ || !rhs.end_ ? std::nullopt : std::optional{ std::max(*lhs.end_, *rhs.end_) } };
}

//! Only a rectangular union with the same aspect group is representable here.
[[nodiscard]] inline auto merge_compatible(image_region const &lhs, image_region const &rhs) noexcept
  -> std::optional<image_region>
{
  if (lhs.aspects_ != rhs.aspects_) { return std::nullopt; }
  if (lhs.mips_ == rhs.mips_ && adjacent(lhs.layers_, rhs.layers_)) {
    return image_region{
      .aspects_ = lhs.aspects_, .mips_ = lhs.mips_, .layers_ = interval_union(lhs.layers_, rhs.layers_)
    };
  }
  if (lhs.layers_ == rhs.layers_ && adjacent(lhs.mips_, rhs.mips_)) {
    return image_region{
      .aspects_ = lhs.aspects_, .mips_ = interval_union(lhs.mips_, rhs.mips_), .layers_ = lhs.layers_
    };
  }
  return std::nullopt;
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_RANGES_HPP
