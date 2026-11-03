// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "vkexec/detail/resource_state_tracker_helpers.hpp"
#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier_params.hpp>
#include <vkexec/detail/resource_barrier_coalescing.hpp>
#include <vkexec/detail/resource_ranges.hpp>
#include <vkexec/resource_use.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {

constexpr VkDeviceSize begin = 0;
constexpr VkDeviceSize quarter = 128;
constexpr VkDeviceSize middle = 256;
constexpr VkDeviceSize three_quarters = 384;
constexpr VkDeviceSize end = 512;
constexpr std::size_t split_count = 3;
constexpr std::size_t one_region = 1;
constexpr std::size_t first_step = 0;
constexpr std::size_t second_step = 1;
constexpr std::uint32_t family = 0;

}// namespace

TEST_CASE("buffer interval algebra uses half-open bounds", "[vkexec][ranges]")
{
  using vkexec::detail::adjacent;
  using vkexec::detail::buffer_range;
  using vkexec::detail::contains;
  using vkexec::detail::intersection;
  using vkexec::detail::overlaps;
  using vkexec::detail::region_size;
  using vkexec::detail::split;

  buffer_range const first{ .begin_ = begin, .end_ = middle };
  buffer_range const partial{ .begin_ = quarter, .end_ = three_quarters };
  buffer_range const tail{ .begin_ = middle, .end_ = std::nullopt };
  REQUIRE(overlaps(first, partial));
  REQUIRE_FALSE(overlaps(first, tail));
  REQUIRE(adjacent(first, tail));
  REQUIRE(intersection(first, partial) == buffer_range{ .begin_ = quarter, .end_ = middle });
  REQUIRE_FALSE(intersection(first, tail));
  REQUIRE(contains(tail, buffer_range{ .begin_ = three_quarters, .end_ = end }));
  REQUIRE_FALSE(contains(first, tail));
  REQUIRE(region_size(tail) == VK_WHOLE_SIZE);
  REQUIRE(region_size(first) == middle);
  auto const pieces = split(tail, three_quarters);
  REQUIRE(pieces.has_value());
  REQUIRE(pieces->first == buffer_range{ .begin_ = middle, .end_ = three_quarters });
  REQUIRE(pieces->second == buffer_range{ .begin_ = three_quarters, .end_ = std::nullopt });
  REQUIRE_FALSE(split(first, begin));
  REQUIRE_FALSE(split(first, middle));
}

TEST_CASE("buffer normalization validates finite ranges without adding whole size", "[vkexec][ranges]")
{
  using vkexec::detail::normalize;

  vkexec::buffer_use use{ .offset_ = quarter, .size_ = middle };
  auto range = normalize(use);
  REQUIRE(range.has_value());
  REQUIRE(range->begin_ == quarter);
  REQUIRE(range->end_ == three_quarters);
  use.size_ = VK_WHOLE_SIZE;
  range = normalize(use);
  REQUIRE(range.has_value());
  REQUIRE_FALSE(range->end_);
  use.size_ = 0;
  REQUIRE_FALSE(normalize(use));
  use.offset_ = std::numeric_limits<VkDeviceSize>::max() - quarter;
  use.size_ = middle;
  REQUIRE_FALSE(normalize(use));
  use.size_ = quarter;
  REQUIRE(normalize(use));
  use.offset_ = std::numeric_limits<VkDeviceSize>::max();
  use.size_ = VK_WHOLE_SIZE;
  REQUIRE_FALSE(normalize(use));
}

TEST_CASE("partitioning clones complete frontiers and merging preserves them", "[vkexec][ranges]")
{
  using vkexec::detail::buffer_region_state;
  using vkexec::detail::merge_buffer_regions;
  using vkexec::detail::partition_buffer_regions;
  using vkexec::detail::tracked_buffer;

  tracked_buffer const writer{ .access_ = vkexec::resource_access::write,
    .scope_ = { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .access_ = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT },
    .step_ = first_step,
    .family_ = family };
  tracked_buffer const reader{ .access_ = vkexec::resource_access::read,
    .scope_ = { .stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, .access_ = VK_ACCESS_2_TRANSFER_READ_BIT },
    .step_ = second_step,
    .family_ = family };
  std::vector const original{ buffer_region_state{ .range_ = { .begin_ = begin, .end_ = end },
    .family_ = family,
    .accesses_ = { .anchor_ = writer, .readers_ = { reader } } } };
  auto pieces = partition_buffer_regions(original, { .begin_ = quarter, .end_ = three_quarters });
  REQUIRE(pieces.has_value());
  REQUIRE(pieces->size() == split_count);
  for (auto const &piece : *pieces) {
    REQUIRE(piece.accesses_.anchor_ == writer);
    REQUIRE(piece.accesses_.readers_ == std::vector{ reader });
    REQUIRE(piece.family_ == family);
  }
  auto differing = *pieces;
  differing.at(second_step).accesses_.readers_.clear();
  merge_buffer_regions(differing);
  REQUIRE(differing.size() == split_count);
  merge_buffer_regions(*pieces);
  REQUIRE(pieces->size() == one_region);
  REQUIRE(pieces->front().range_ == original.front().range_);
}

TEST_CASE("partitioning fills finite holes and rejects open uncovered tails", "[vkexec][ranges]")
{
  using vkexec::detail::buffer_range;
  using vkexec::detail::buffer_region_state;
  using vkexec::detail::partition_buffer_regions;

  std::vector const original{ buffer_region_state{
    .range_ = { .begin_ = quarter, .end_ = middle }, .family_ = family, .accesses_ = {} } };
  auto const open_extension = partition_buffer_regions(original, { .begin_ = begin, .end_ = std::nullopt });
  REQUIRE_FALSE(open_extension.has_value());

  auto const finite = partition_buffer_regions(original, { .begin_ = begin, .end_ = end });
  REQUIRE(finite.has_value());
  REQUIRE(finite->size() == split_count);
  REQUIRE(finite->front().range_ == buffer_range{ .begin_ = begin, .end_ = quarter });
  REQUIRE(finite->at(second_step).range_ == original.front().range_);
  REQUIRE(finite->back().range_ == buffer_range{ .begin_ = middle, .end_ = end });

  auto const first_open = partition_buffer_regions({}, { .begin_ = begin, .end_ = std::nullopt });
  REQUIRE(first_open.has_value());
  REQUIRE(first_open->size() == one_region);
  REQUIRE(first_open->front().range_ == buffer_range{ .begin_ = begin, .end_ = std::nullopt });
}

TEST_CASE("partitioning rejects finite cuts of open tracked buffer ranges", "[vkexec][ranges]")
{
  using vkexec::detail::buffer_region_state;
  using vkexec::detail::partition_buffer_regions;

  std::vector const original{ buffer_region_state{
    .range_ = { .begin_ = begin, .end_ = std::nullopt }, .family_ = family, .accesses_ = {} } };
  auto const pieces = partition_buffer_regions(original, { .begin_ = begin, .end_ = end });
  REQUIRE_FALSE(pieces.has_value());
}

TEST_CASE("barrier coalescing preserves synchronization scopes and transfer pairs", "[vkexec][ranges]")
{
  using vkexec::detail::merge_barriers;

  vkexec::buffer_barrier_params first{ .offset_ = begin,
    .size_ = quarter,
    .src_stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    .dst_stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    .src_access_ = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    .dst_access_ = VK_ACCESS_2_TRANSFER_READ_BIT };
  auto second = first;
  second.offset_ = quarter;
  auto merged = first;
  REQUIRE(merge_barriers(merged, second));
  REQUIRE(merged.size_ == middle);
  second.dst_access_ = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  REQUIRE_FALSE(merge_barriers(first, second));
  second = first;
  second.offset_ = quarter;
  constexpr std::uint32_t other_family = 1;
  first.src_queue_family_ = second.src_queue_family_ = family;
  first.dst_queue_family_ = second.dst_queue_family_ = other_family;
  REQUIRE_FALSE(merge_barriers(first, second));
}

TEST_CASE("image barrier coalescing requires a rectangular union and equal old layouts", "[vkexec][ranges]")
{
  using vkexec::detail::merge_barriers;

  constexpr std::uint32_t base_mip = 0;
  constexpr std::uint32_t next_mip = 1;
  constexpr std::uint32_t mip_count = 2;
  constexpr std::uint32_t next_layer = 1;
  vkexec::image_barrier_params first{};
  first.old_layout_ = VK_IMAGE_LAYOUT_GENERAL;
  first.new_layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  auto second = first;
  second.range_.baseMipLevel = next_mip;
  auto merged = first;
  REQUIRE(merge_barriers(merged, second));
  REQUIRE(merged.range_.baseMipLevel == base_mip);
  REQUIRE(merged.range_.levelCount == mip_count);
  second.old_layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  REQUIRE_FALSE(merge_barriers(first, second));
  second.old_layout_ = first.old_layout_;
  second.range_.baseArrayLayer = next_layer;
  REQUIRE_FALSE(merge_barriers(first, second));
}

// NOLINTEND(readability-function-cognitive-complexity)
