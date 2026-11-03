#ifndef VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HELPERS_HPP
#define VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HELPERS_HPP

#include <vkexec/barrier_params.hpp>
#include <vkexec/config.hpp>
#include <vkexec/detail/resource_barrier_coalescing.hpp>
#include <vkexec/detail/resource_ranges.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#ifdef VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION
#ifndef VKEXEC_HAS_EXCEPTIONS
#error "VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION requires <vkexec/config.hpp> (VKEXEC_HAS_EXCEPTIONS)"
#endif
#if VKEXEC_HAS_EXCEPTIONS
#include <new>
#endif
#endif
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace vkexec::detail {

struct resource_sync_point
{
  std::vector<image_barrier_params> images_before_;
  std::vector<buffer_barrier_params> buffers_before_;
  std::vector<image_barrier_params> images_after_;
  std::vector<buffer_barrier_params> buffers_after_;
};

struct resource_sync_plan
{
  std::vector<resource_sync_point> steps_;
  std::vector<std::pair<std::size_t, std::size_t>> dependencies_;
  struct image_access
  {
    VkImage image_{ VK_NULL_HANDLE };
    image_usage usage_{};
    VkImageLayout final_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
    std::size_t step_{};
    VkImageSubresourceRange range_{};
  };
  std::vector<image_access> image_uses_;
};

struct usage_scope
{
  VkPipelineStageFlags2 stage_{ VK_PIPELINE_STAGE_2_NONE };
  VkAccessFlags2 access_{ VK_ACCESS_2_NONE };
  VkImageLayout layout_{ VK_IMAGE_LAYOUT_UNDEFINED };

  [[nodiscard]] auto operator==(usage_scope const &) const -> bool = default;
};

[[nodiscard]] constexpr auto
  access_mask(resource_access access, VkAccessFlags2 read_mask, VkAccessFlags2 write_mask) noexcept -> VkAccessFlags2
{
  switch (access) {
  case resource_access::read:
    return read_mask;
  case resource_access::write:
    return write_mask;
  case resource_access::read_write:
    return read_mask | write_mask;
  }
  return VK_ACCESS_2_NONE;
}

[[nodiscard]] constexpr auto valid(image_use const &use) noexcept -> bool
{
  switch (use.usage_) {
  case image_usage::sampled_compute:
  case image_usage::sampled_fragment:
  case image_usage::sampled_graphics:
  case image_usage::transfer_source:
    return use.access_ == resource_access::read;
  case image_usage::transfer_destination:
    return use.access_ == resource_access::write;
  case image_usage::storage_compute:
  case image_usage::storage_graphics:
  case image_usage::color_attachment:
  case image_usage::depth_attachment:
    return true;
  }
  return false;
}

[[nodiscard]] constexpr auto valid(buffer_use const &use) noexcept -> bool
{
  switch (use.usage_) {
  case buffer_usage::indirect:
  case buffer_usage::vertex:
  case buffer_usage::index:
  case buffer_usage::uniform_compute:
  case buffer_usage::uniform_vertex:
  case buffer_usage::uniform_fragment:
  case buffer_usage::transfer_source:
    return use.access_ == resource_access::read;
  case buffer_usage::transfer_destination:
    return use.access_ == resource_access::write;
  case buffer_usage::storage_compute:
  case buffer_usage::storage_graphics:
    return true;
  }
  return false;
}

[[nodiscard]] constexpr auto default_image_scope(image_use use) noexcept -> usage_scope
{
  switch (use.usage_) {
  case image_usage::sampled_compute:
    return { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access_ = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
  case image_usage::sampled_fragment:
    return { .stage_ = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .access_ = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
  case image_usage::sampled_graphics:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .access_ = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
  case image_usage::storage_compute:
    return { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access_ = access_mask(use.access_, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
      .layout_ = VK_IMAGE_LAYOUT_GENERAL };
  case image_usage::storage_graphics:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .access_ = access_mask(use.access_, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
      .layout_ = VK_IMAGE_LAYOUT_GENERAL };
  case image_usage::color_attachment:
    return { .stage_ = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .access_ =
        access_mask(use.access_, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
      .layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
  case image_usage::depth_attachment:
    return { .stage_ = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .access_ = access_mask(
        use.access_, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
      .layout_ = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
  case image_usage::transfer_source:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .access_ = VK_ACCESS_2_TRANSFER_READ_BIT,
      .layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL };
  case image_usage::transfer_destination:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .access_ = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL };
  }
  return {};
}

[[nodiscard]] constexpr auto image_scope(image_use use) noexcept -> usage_scope
{
  auto scope = default_image_scope(use);
  if (use.layout_ != VK_IMAGE_LAYOUT_UNDEFINED) { scope.layout_ = use.layout_; }
  return scope;
}

[[nodiscard]] constexpr auto buffer_scope(buffer_use use) noexcept -> usage_scope
{
  switch (use.usage_) {
  case buffer_usage::indirect:
    return { .stage_ = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, .access_ = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT };
  case buffer_usage::vertex:
    return { .stage_ = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
      .access_ = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT };
  case buffer_usage::index:
    return { .stage_ = VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, .access_ = VK_ACCESS_2_INDEX_READ_BIT };
  case buffer_usage::uniform_compute:
    return { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .access_ = VK_ACCESS_2_UNIFORM_READ_BIT };
  case buffer_usage::uniform_vertex:
    return { .stage_ = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, .access_ = VK_ACCESS_2_UNIFORM_READ_BIT };
  case buffer_usage::uniform_fragment:
    return { .stage_ = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, .access_ = VK_ACCESS_2_UNIFORM_READ_BIT };
  case buffer_usage::storage_compute:
    return { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access_ = access_mask(use.access_, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) };
  case buffer_usage::storage_graphics:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .access_ = access_mask(use.access_, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) };
  case buffer_usage::transfer_source:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, .access_ = VK_ACCESS_2_TRANSFER_READ_BIT };
  case buffer_usage::transfer_destination:
    return { .stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, .access_ = VK_ACCESS_2_TRANSFER_WRITE_BIT };
  }
  return {};
}

struct tracked_access
{
  resource_access access_{};
  usage_scope scope_;
  std::size_t step_{};
  std::uint32_t family_{};
  VkQueue queue_{ VK_NULL_HANDLE };

  [[nodiscard]] auto operator==(tracked_access const &) const -> bool = default;
};

using tracked_image = tracked_access;
using tracked_buffer = tracked_access;

template<class Access> struct access_frontier
{
  std::optional<Access> anchor_;
  std::vector<Access> readers_;

  [[nodiscard]] auto operator==(access_frontier const &) const -> bool = default;
};

struct image_region_state
{
  image_region region_;
  VkImageLayout layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
  std::uint32_t family_{ VK_QUEUE_FAMILY_IGNORED };
  access_frontier<tracked_image> accesses_;
};

struct buffer_region_state
{
  buffer_range range_;
  std::uint32_t family_{ VK_QUEUE_FAMILY_IGNORED };
  access_frontier<tracked_buffer> accesses_;
};

struct tracked_image_resource
{
  VkImage image_{ VK_NULL_HANDLE };
  std::vector<image_region_state> regions_;
  std::optional<image_extent> extent_;
};

struct tracked_buffer_resource
{
  VkBuffer buffer_{ VK_NULL_HANDLE };
  std::vector<buffer_region_state> regions_;
  std::optional<VkDeviceSize> size_;
  VkSharingMode sharing_mode_{ VK_SHARING_MODE_EXCLUSIVE };
};

struct resource_region_counts
{
  std::size_t buffers_{};
  std::size_t images_{};
};

//! Test-only fault seam. Active only when `VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION` is defined
//! for a whole test executable (see `vkexec_core_tests`) so inline definitions stay ODR-consistent.
struct resource_allocation_fault
{
#if defined(VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION) && VKEXEC_HAS_EXCEPTIONS
  static constexpr bool enabled = true;
  static inline thread_local int remaining_{};

  static auto arm(int count) noexcept -> void { remaining_ = count; }

  static auto disarm() noexcept -> void { remaining_ = 0; }
#else
  static constexpr bool enabled = false;
  static auto arm(int /*unused*/) noexcept -> void {}

  static auto disarm() noexcept -> void {}
#endif

  //! Throws on the Nth armed checkpoint (`arm(1)` → first call, `arm(2)` → second, …).
  static auto maybe_throw() noexcept(!enabled) -> void
  {
#if defined(VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION) && VKEXEC_HAS_EXCEPTIONS
    if (remaining_ > 0) {
      --remaining_;
      if (remaining_ == 0) { throw std::bad_alloc{}; }
    }
#endif
  }
};

//! Copies frontiers into every child and creates empty frontiers for uncovered bytes.
//! Rejects finite cuts of open ranges and open uncovered gaps that would retain an unproven symbolic tail.
[[nodiscard]] inline auto partition_buffer_regions(std::vector<buffer_region_state> const &regions, buffer_range range)
  -> result<std::vector<buffer_region_state>>
{
  std::vector<buffer_region_state> partitioned;
  std::optional<VkDeviceSize> cursor = range.begin_;
  bool const extending_tracked = !regions.empty();
  for (auto const &region : regions) {
    auto const common = intersection(region.range_, range);
    if (!common) {
      partitioned.push_back(region);
      continue;
    }
    if (cursor && *cursor < common->begin_) {
      buffer_range const gap{ .begin_ = *cursor, .end_ = common->begin_ };
      if (ambiguous_open_uncovered(gap, extending_tracked)) {
        return fail(errc::invalid_argument,
          "graph buffer use extends a finite tracked range into an open suffix; register buffer_extent to resolve the "
          "bound");
      }
      partitioned.push_back(buffer_region_state{ .range_ = gap, .family_ = VK_QUEUE_FAMILY_IGNORED, .accesses_ = {} });
    }
    if (auto const pieces = split(region.range_, common->begin_)) {
      auto left = region;
      left.range_ = pieces->first;
      partitioned.push_back(std::move(left));
    }
    auto middle = region;
    middle.range_ = *common;
    partitioned.push_back(std::move(middle));
    if (common->end_) {
      if (ambiguous_open_remainder(region.range_, *common->end_)) {
        return fail(errc::invalid_argument,
          "graph buffer use splits an open range at a finite end; register buffer_extent to resolve the bound");
      }
      if (auto const pieces = split(region.range_, *common->end_)) {
        auto right = region;
        right.range_ = pieces->second;
        partitioned.push_back(std::move(right));
      }
    }
    cursor = common->end_;
  }
  if (cursor && (!range.end_ || *cursor < *range.end_)) {
    buffer_range const gap{ .begin_ = *cursor, .end_ = range.end_ };
    if (ambiguous_open_uncovered(gap, extending_tracked)) {
      return fail(errc::invalid_argument,
        "graph buffer use extends a finite tracked range into an open suffix; register buffer_extent to resolve the "
        "bound");
    }
    partitioned.push_back(buffer_region_state{ .range_ = gap, .family_ = VK_QUEUE_FAMILY_IGNORED, .accesses_ = {} });
  }
  std::ranges::sort(
    partitioned, {}, [](buffer_region_state const &region) -> VkDeviceSize { return region.range_.begin_; });
  return partitioned;
}

inline auto merge_buffer_regions(std::vector<buffer_region_state> &regions) -> void
{
  std::size_t retained{};
  for (std::size_t index{}; index < regions.size(); ++index) {
    auto &region = regions.at(index);
    if (retained != 0) {
      auto &previous = regions.at(retained - 1);
      if (adjacent(previous.range_, region.range_) && previous.family_ == region.family_
          && previous.accesses_.anchor_ == region.accesses_.anchor_
          && previous.accesses_.readers_ == region.accesses_.readers_) {
        previous.range_.end_ = region.range_.end_;
        continue;
      }
    }
    if (retained != index) { regions.at(retained) = std::move(region); }
    ++retained;
  }
  regions.resize(retained);
}

[[nodiscard]] inline auto partition_image_regions(std::vector<image_region_state> const &regions, image_region region)
  -> result<std::vector<image_region_state>>
{
  std::vector<image_region_state> partitioned;
  std::vector<image_region> uncovered{ region };
  for (auto const &state : regions) {
    auto const common = intersection(state.region_, region);
    if (!common) {
      partitioned.push_back(state);
      continue;
    }
    if (common->mips_.end_ && ambiguous_open_remainder(state.region_.mips_, *common->mips_.end_)) {
      return fail(errc::invalid_argument,
        "graph image use splits an open mip range at a finite end; register image_extent to resolve the bound");
    }
    if (common->layers_.end_ && ambiguous_open_remainder(state.region_.layers_, *common->layers_.end_)) {
      return fail(errc::invalid_argument,
        "graph image use splits an open layer range at a finite end; register image_extent to resolve the bound");
    }
    for (auto const &remainder : subtract(state.region_, *common)) {
      auto piece = state;
      piece.region_ = remainder;
      partitioned.push_back(std::move(piece));
    }
    auto middle = state;
    middle.region_ = *common;
    partitioned.push_back(std::move(middle));
    std::vector<image_region> remaining;
    for (auto const &gap : uncovered) { std::ranges::copy(subtract(gap, *common), std::back_inserter(remaining)); }
    uncovered = std::move(remaining);
  }
  for (auto const &gap : uncovered) {
    if (std::ranges::any_of(regions,
          [&gap](image_region_state const &state) -> bool { return ambiguous_open_uncovered(gap, state.region_); })) {
      return fail(errc::invalid_argument,
        "graph image use extends a finite tracked range into an open suffix; register image_extent to resolve the "
        "bound");
    }
    partitioned.push_back(image_region_state{ .region_ = gap, .accesses_ = {} });
  }
  return partitioned;
}

inline auto merge_image_regions(std::vector<image_region_state> &regions) -> void
{
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t left{}; left < regions.size(); ++left) {
      for (std::size_t right = left + 1; right < regions.size();) {
        auto &lhs = regions.at(left);
        auto const &rhs = regions.at(right);
        auto const combined = merge_compatible(lhs.region_, rhs.region_);
        if (combined && lhs.layout_ == rhs.layout_ && lhs.family_ == rhs.family_ && lhs.accesses_ == rhs.accesses_) {
          lhs.region_ = *combined;
          regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(right));
          changed = true;
        } else {
          ++right;
        }
      }
    }
  }
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HELPERS_HPP
