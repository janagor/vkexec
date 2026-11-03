// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "vkexec/detail/resource_state_tracker_helpers.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <vkexec/config.hpp>
#include <vkexec/detail/resource_ranges.hpp>
#include <vkexec/detail/resource_state_tracker.hpp>
#include <vkexec/error.hpp>
#include <vkexec/resource_use.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#ifdef VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION
#ifndef VKEXEC_HAS_EXCEPTIONS
#error "VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION requires <vkexec/config.hpp> (VKEXEC_HAS_EXCEPTIONS)"
#endif
#if VKEXEC_HAS_EXCEPTIONS
#include <new>
#endif
#endif
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {

constexpr std::uint32_t base = 0;
constexpr std::uint32_t next = 1;
constexpr std::uint32_t middle_extent = 2;
constexpr std::uint32_t last = 3;
constexpr std::uint32_t extent = 4;
constexpr std::uint32_t one = 1;
constexpr std::size_t first_step = 0;
constexpr std::size_t second_step = 1;
constexpr std::size_t third_step = 2;
constexpr std::size_t fourth_step = 3;
constexpr std::size_t step_count = 4;
constexpr std::size_t one_barrier = 1;
constexpr std::size_t two_barriers = 2;
constexpr std::uint32_t family = 0;
constexpr std::uint32_t other_family = 1;
constexpr VkImageAspectFlags depth_stencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

[[nodiscard]] auto fake_image(void *storage) -> VkImage { return static_cast<VkImage>(storage); }

[[nodiscard]] constexpr auto range(std::uint32_t mip = base,
  std::uint32_t mips = one,
  std::uint32_t layer = base,
  std::uint32_t layers = one,
  VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT) -> VkImageSubresourceRange
{
  return {
    .aspectMask = aspects, .baseMipLevel = mip, .levelCount = mips, .baseArrayLayer = layer, .layerCount = layers
  };
}

[[nodiscard]] auto has_edge(vkexec::detail::resource_sync_plan const &plan, std::size_t source, std::size_t destination)
  -> bool
{ return std::ranges::find(plan.dependencies_, std::pair{ source, destination }) != plan.dependencies_.end(); }

auto require_range(VkImageSubresourceRange actual, VkImageSubresourceRange expected) -> void
{
  REQUIRE(actual.aspectMask == expected.aspectMask);
  REQUIRE(actual.baseMipLevel == expected.baseMipLevel);
  REQUIRE(actual.levelCount == expected.levelCount);
  REQUIRE(actual.baseArrayLayer == expected.baseArrayLayer);
  REQUIRE(actual.layerCount == expected.layerCount);
}

}// namespace

TEST_CASE("image rectangle subtraction preserves four surrounding regions", "[vkexec][ranges]")
{
  using vkexec::detail::image_region_state;
  using vkexec::detail::merge_image_regions;
  using vkexec::detail::normalize;
  using vkexec::detail::overlaps;
  using vkexec::detail::partition_image_regions;
  using vkexec::detail::subtract;

  auto const whole = normalize(range(base, extent, base, extent));
  auto const middle = normalize(range(next, middle_extent, next, middle_extent));
  REQUIRE(whole.has_value());
  REQUIRE(middle.has_value());
  auto const pieces = subtract(*whole, *middle);
  REQUIRE(pieces.size() == extent);
  for (std::size_t index{}; index < pieces.size(); ++index) {
    REQUIRE_FALSE(overlaps(pieces.at(index), *middle));
    for (std::size_t other = index + 1; other < pieces.size(); ++other) {
      REQUIRE_FALSE(overlaps(pieces.at(index), pieces.at(other)));
    }
  }
  std::vector<image_region_state> states{ image_region_state{ .region_ = *whole, .accesses_ = {} } };
  auto partitioned = partition_image_regions(states, *middle);
  REQUIRE(partitioned.has_value());
  states = std::move(*partitioned);
  merge_image_regions(states);
  REQUIRE(states.size() == one_barrier);
  REQUIRE(states.front().region_ == *whole);
  REQUIRE(subtract(*whole, *whole).empty());
}

TEST_CASE("image partitioning accepts disjoint finite mips that share remaining layers", "[vkexec][ranges]")
{
  using vkexec::detail::image_region_state;
  using vkexec::detail::normalize;
  using vkexec::detail::partition_image_regions;

  auto const mip0 = normalize(range(base, one, base, VK_REMAINING_ARRAY_LAYERS));
  auto const mip1 = normalize(range(next, one, base, VK_REMAINING_ARRAY_LAYERS));
  REQUIRE(mip0.has_value());
  REQUIRE(mip1.has_value());
  std::vector<image_region_state> const states{ image_region_state{ .region_ = *mip0, .accesses_ = {} } };
  auto const partitioned = partition_image_regions(states, *mip1);
  REQUIRE(partitioned.has_value());
  REQUIRE(partitioned->size() == two_barriers);
}

TEST_CASE("image range normalization preserves symbolic remaining counts", "[vkexec][ranges]")
{
  using vkexec::detail::normalize;
  using vkexec::detail::subresource_range;

  auto const remaining = range(next, VK_REMAINING_MIP_LEVELS, middle_extent, VK_REMAINING_ARRAY_LAYERS);
  auto const normalized = normalize(remaining);
  REQUIRE(normalized.has_value());
  REQUIRE_FALSE(normalized->mips_.end_);
  REQUIRE_FALSE(normalized->layers_.end_);
  require_range(subresource_range(*normalized), remaining);
  REQUIRE_FALSE(normalize(range(base, 0)));
  REQUIRE_FALSE(normalize(range(base, one, base, 0)));
  REQUIRE_FALSE(normalize(range(std::numeric_limits<std::uint32_t>::max() - next, extent)));
  REQUIRE_FALSE(normalize(range(base, one, std::numeric_limits<std::uint32_t>::max(), VK_REMAINING_ARRAY_LAYERS)));
  REQUIRE_FALSE(normalize(range(base, one, base, one, VK_IMAGE_ASPECT_PLANE_0_BIT)));
}

TEST_CASE("disjoint mips and layers stay independent within a pass", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(image, range(), vkexec::image_usage::transfer_destination), first_step, family));
  REQUIRE(tracker.use(
    vkexec::read(image, range(next), vkexec::image_usage::sampled_compute, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
    first_step,
    family));
  REQUIRE(tracker.use(
    vkexec::write(image, range(base, one, next), vkexec::image_usage::storage_compute), second_step, other_family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
  REQUIRE(plan.steps_.at(first_step).images_after_.empty());
  REQUIRE(plan.steps_.at(second_step).images_before_.front().src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
  REQUIRE(plan.image_uses_.size() == third_step + 1);
  require_range(plan.image_uses_.at(second_step).range_, range(next));
}

TEST_CASE("partial image layers synchronize only their intersection and initialize gaps", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, range(base, one, base, middle_extent), vkexec::image_usage::transfer_destination),
      first_step,
      family));
  REQUIRE(tracker.use(
    vkexec::read(
      image, range(base, one, next, middle_extent), vkexec::image_usage::sampled_compute, VK_IMAGE_LAYOUT_GENERAL),
    second_step,
    family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  auto const &barriers = plan.steps_.at(second_step).images_before_;
  REQUIRE(barriers.size() == two_barriers);
  for (auto const &barrier : barriers) {
    REQUIRE(barrier.new_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    REQUIRE(barrier.range_.layerCount == one);
    if (barrier.range_.baseArrayLayer == next) {
      REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    } else {
      REQUIRE(barrier.range_.baseArrayLayer == middle_extent);
      REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_GENERAL);
    }
  }
}

TEST_CASE("spanning image use retains different old layouts and predecessors", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(image, range(), vkexec::image_usage::transfer_destination), first_step, family));
  REQUIRE(tracker.use(vkexec::write(image, range(next), vkexec::image_usage::storage_compute), second_step, family));
  REQUIRE(tracker.use(
    vkexec::read(image, range(base, middle_extent), vkexec::image_usage::sampled_fragment), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE(has_edge(plan, second_step, third_step));
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
  auto const &barriers = plan.steps_.at(third_step).images_before_;
  REQUIRE(barriers.size() == two_barriers);
  for (auto const &barrier : barriers) {
    REQUIRE(barrier.range_.levelCount == one);
    REQUIRE(barrier.old_layout_
            == (barrier.range_.baseMipLevel == base ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL));
  }
}

TEST_CASE("invalid image gap reads do not mutate tracked layouts or plan records", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(image, range(), vkexec::image_usage::transfer_destination), first_step, family));
  REQUIRE_FALSE(tracker.use(
    vkexec::read(image, range(base, middle_extent), vkexec::image_usage::sampled_fragment), second_step, family));
  REQUIRE(tracker.use(vkexec::read(image, range(), vkexec::image_usage::sampled_fragment), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).images_before_.empty());
  REQUIRE(plan.image_uses_.size() == two_barriers);
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
  REQUIRE(plan.steps_.at(third_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
}

TEST_CASE("partial image transfer uses matching releases and acquires", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(image, range(base, extent, base, extent), vkexec::image_usage::storage_compute), first_step, family));
  auto const middle = range(next, middle_extent, next, middle_extent);
  REQUIRE(tracker.use(vkexec::read(image, middle, vkexec::image_usage::sampled_compute), second_step, other_family));
  REQUIRE(tracker.use(vkexec::read(image, range(), vkexec::image_usage::sampled_compute), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_after_.size() == one_barrier);
  auto const &release = plan.steps_.at(first_step).images_after_.front();
  auto const &acquire = plan.steps_.at(second_step).images_before_.front();
  require_range(release.range_, middle);
  require_range(acquire.range_, middle);
  REQUIRE(release.old_layout_ == acquire.old_layout_);
  REQUIRE(release.new_layout_ == acquire.new_layout_);
  REQUIRE(release.src_queue_family_ == family);
  REQUIRE(release.dst_queue_family_ == other_family);
  REQUIRE(acquire.src_queue_family_ == release.src_queue_family_);
  REQUIRE(acquire.dst_queue_family_ == release.dst_queue_family_);
  REQUIRE(plan.steps_.at(third_step).images_before_.front().src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
}

TEST_CASE("render-pass final layouts affect only the declared image region", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(image, range(base, middle_extent), vkexec::image_usage::storage_compute), first_step, family));
  auto attachment = vkexec::write(image, range(next), vkexec::image_usage::color_attachment);
  attachment.final_layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  REQUIRE(tracker.use_attachment(attachment, VK_IMAGE_LAYOUT_UNDEFINED, second_step, family));
  REQUIRE(tracker.use(
    vkexec::read(image, range(base, middle_extent), vkexec::image_usage::sampled_fragment), third_step, family));
  auto const plan = std::move(tracker).finish();
  auto const &before = plan.steps_.at(second_step).images_before_.front();
  require_range(before.range_, range(next));
  REQUIRE(before.old_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(before.new_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(plan.steps_.at(third_step).images_before_.size() == two_barriers);
  for (auto const &barrier : plan.steps_.at(third_step).images_before_) {
    REQUIRE(barrier.old_layout_
            == (barrier.range_.baseMipLevel == base ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));
  }
}

TEST_CASE("unregistered remaining image ranges reject finite splits of open tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  auto const whole = range(base, VK_REMAINING_MIP_LEVELS, base, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(tracker.use(vkexec::write(image, whole, vkexec::image_usage::storage_compute), first_step, family));
  REQUIRE_FALSE(tracker.use(
    vkexec::write(image, range(next, middle_extent, next, middle_extent), vkexec::image_usage::transfer_destination),
    second_step,
    family));
  REQUIRE(tracker.region_counts().images_ == one_barrier);
}

TEST_CASE("unregistered finite image uses reject later remaining-count extensions", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(image, range(base, one, base, one), vkexec::image_usage::storage_compute), first_step, family));
  auto const remaining = range(base, VK_REMAINING_MIP_LEVELS, base, VK_REMAINING_ARRAY_LAYERS);
  auto const failed =
    tracker.use(vkexec::write(image, remaining, vkexec::image_usage::transfer_destination), second_step, family);
  REQUIRE_FALSE(failed);
  REQUIRE(failed.error().code_ == vkexec::make_error_code(vkexec::errc::invalid_argument));
  REQUIRE(failed.error().message().find("open suffix") != std::string::npos);
  REQUIRE(tracker.region_counts().images_ == one_barrier);
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).images_before_.empty());
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
}

TEST_CASE("disjoint finite image mips with remaining layers are accepted without registration",
  "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  auto const mip0 = range(base, one, base, VK_REMAINING_ARRAY_LAYERS);
  auto const mip1 = range(next, one, base, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(tracker.use(vkexec::write(image, mip0, vkexec::image_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(vkexec::write(image, mip1, vkexec::image_usage::storage_compute), second_step, family));
  REQUIRE(tracker.region_counts().images_ == two_barriers);
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == one_barrier);
  require_range(plan.steps_.at(second_step).images_before_.front().range_, mip1);
  REQUIRE(plan.steps_.at(second_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_UNDEFINED);
}

TEST_CASE("independent depth and stencil remaining-layer ranges are accepted without registration",
  "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  auto const depth = range(base, one, base, VK_REMAINING_ARRAY_LAYERS, VK_IMAGE_ASPECT_DEPTH_BIT);
  auto const stencil = range(base, one, base, VK_REMAINING_ARRAY_LAYERS, VK_IMAGE_ASPECT_STENCIL_BIT);
  REQUIRE(tracker.use(vkexec::write(image, depth, vkexec::image_usage::depth_attachment), first_step, family));
  REQUIRE(tracker.use(vkexec::write(image, stencil, vkexec::image_usage::depth_attachment), second_step, family));
  REQUIRE(tracker.region_counts().images_ == two_barriers);
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
}

TEST_CASE("registered finite image uses accept later remaining-count extensions", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.register_extent(vkexec::image_extent{ .image_ = image, .mip_levels_ = extent, .array_layers_ = extent }));
  REQUIRE(tracker.use(
    vkexec::write(image, range(base, extent, base, extent), vkexec::image_usage::storage_compute), first_step, family));
  auto const remaining = range(base, VK_REMAINING_MIP_LEVELS, base, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(tracker.use(vkexec::read(image, remaining, vkexec::image_usage::sampled_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == one_barrier);
  require_range(plan.steps_.at(second_step).images_before_.front().range_, range(base, extent, base, extent));
  REQUIRE(plan.steps_.at(second_step).images_before_.front().range_.levelCount != VK_REMAINING_MIP_LEVELS);
  REQUIRE(plan.steps_.at(second_step).images_before_.front().range_.layerCount != VK_REMAINING_ARRAY_LAYERS);
}

TEST_CASE("registered remaining image ranges clamp away empty open tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.register_extent(vkexec::image_extent{ .image_ = image, .mip_levels_ = extent, .array_layers_ = extent }));
  auto const whole = range(base, VK_REMAINING_MIP_LEVELS, base, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(tracker.use(vkexec::write(image, whole, vkexec::image_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(
    vkexec::write(image, range(next, middle_extent, next, middle_extent), vkexec::image_usage::transfer_destination),
    second_step,
    family));
  auto const tail = range(last, VK_REMAINING_MIP_LEVELS, last, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(tracker.use(vkexec::read(image, tail, vkexec::image_usage::sampled_compute), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  REQUIRE(plan.steps_.at(third_step).images_before_.size() == one_barrier);
  require_range(plan.steps_.at(third_step).images_before_.front().range_, range(last, one, last, one));
}

TEST_CASE("depth stencil declarations preserve coupled barriers or separate aspects", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  SECTION("combined aspects stay coupled")
  {
    vkexec::detail::resource_state_tracker tracker{ step_count };
    auto const both = range(base, middle_extent, base, one, depth_stencil);
    REQUIRE(tracker.use(vkexec::write(image, both, vkexec::image_usage::depth_attachment), first_step, family));
    auto const selected = range(next, one, base, one, depth_stencil);
    REQUIRE(tracker.use(vkexec::read(image, selected, vkexec::image_usage::sampled_fragment), second_step, family));
    REQUIRE_FALSE(tracker.use(
      vkexec::write(
        image, range(base, one, base, one, VK_IMAGE_ASPECT_DEPTH_BIT), vkexec::image_usage::depth_attachment),
      third_step,
      family));
    auto const plan = std::move(tracker).finish();
    require_range(plan.steps_.at(second_step).images_before_.front().range_, selected);
  }
  SECTION("separate aspects require caller-enabled separate depth stencil layouts")
  {
    vkexec::detail::resource_state_tracker tracker{ step_count };
    REQUIRE(tracker.use(
      vkexec::write(
        image, range(base, one, base, one, VK_IMAGE_ASPECT_DEPTH_BIT), vkexec::image_usage::depth_attachment),
      first_step,
      family));
    REQUIRE(tracker.use(
      vkexec::write(
        image, range(base, one, base, one, VK_IMAGE_ASPECT_STENCIL_BIT), vkexec::image_usage::depth_attachment),
      first_step,
      family));
    auto const plan = std::move(tracker).finish();
    REQUIRE(plan.dependencies_.empty());
    REQUIRE(plan.steps_.at(first_step).images_before_.size() == two_barriers);
  }
}

TEST_CASE("overlapping conflicting image declarations in one pass are rejected atomically", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(image, range(next), vkexec::image_usage::storage_compute), first_step, family));
  REQUIRE_FALSE(tracker.use(
    vkexec::read(image, range(base, middle_extent), vkexec::image_usage::sampled_compute, VK_IMAGE_LAYOUT_GENERAL),
    first_step,
    family));
  REQUIRE(tracker.use(vkexec::read(image, range(base), vkexec::image_usage::sampled_compute, VK_IMAGE_LAYOUT_GENERAL),
    second_step,
    family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
  REQUIRE(plan.steps_.at(first_step).images_before_.size() == one_barrier);
}

TEST_CASE("image rectangles match a deterministic subresource cell reference", "[vkexec][pass][ranges]")
{
  constexpr std::size_t operation_count = 160;
  constexpr std::uint32_t seed = 0x1A6E5U;
  constexpr std::array aspects{ VkImageAspectFlags{ VK_IMAGE_ASPECT_DEPTH_BIT },
    VkImageAspectFlags{ VK_IMAGE_ASPECT_STENCIL_BIT } };
  constexpr std::size_t cell_count = aspects.size() * extent * extent;
  constexpr std::array access_modes{
    vkexec::resource_access::read, vkexec::resource_access::write, vkexec::resource_access::read_write
  };
  struct cell_state
  {
    bool initialized_{};
    VkImageLayout layout_{ VK_IMAGE_LAYOUT_GENERAL };
    std::optional<std::size_t> anchor_;
    std::vector<std::size_t> readers_;
  };
  struct cell_barrier
  {
    bool present_{};
    VkImageLayout old_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
    VkImageLayout new_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
    VkPipelineStageFlags2 source_stage_{};
    VkAccessFlags2 source_access_{};
  };
  auto const cell_index = [](std::size_t aspect, std::uint32_t mip, std::uint32_t layer) -> std::size_t {
    return (((aspect * extent) + mip) * extent) + layer;
  };
  std::array<cell_state, cell_count> cells{};
  std::array<std::array<cell_barrier, cell_count>, operation_count> expected{};
  std::array<vkexec::detail::usage_scope, operation_count> scopes{};
  std::array<vkexec::resource_access, operation_count> accesses{};
  std::set<std::pair<std::size_t, std::size_t>> edges;
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp,bugprone-random-generator-seed) -- deterministic replay
  std::mt19937 random{ seed };
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ operation_count };
  for (std::size_t step{}; step < operation_count; ++step) {
    auto const aspect = random() % aspects.size();
    auto const mip = static_cast<std::uint32_t>(random()) % extent;
    auto const layer = static_cast<std::uint32_t>(random()) % extent;
    auto const mips = one + (static_cast<std::uint32_t>(random()) % (extent - mip));
    auto const layers = one + (static_cast<std::uint32_t>(random()) % (extent - layer));
    auto const access = access_modes.at(random() % access_modes.size());
    auto const usage = access == vkexec::resource_access::read && (random() & 1U) != 0
                         ? vkexec::image_usage::sampled_compute
                         : vkexec::image_usage::storage_compute;
    vkexec::image_use const use{ .image_ = image,
      .range_ = range(mip, mips, layer, layers, aspects.at(aspect)),
      .usage_ = usage,
      .access_ = access,
      .initial_layout_ = VK_IMAGE_LAYOUT_GENERAL };
    auto const scope = vkexec::detail::image_scope(use);
    scopes.at(step) = scope;
    accesses.at(step) = access;
    REQUIRE(tracker.use(use, step, family));
    for (auto current_mip = mip; current_mip < mip + mips; ++current_mip) {
      for (auto current_layer = layer; current_layer < layer + layers; ++current_layer) {
        auto const index = cell_index(aspect, current_mip, current_layer);
        auto &cell = cells.at(index);
        auto &barrier = expected.at(step).at(index);
        auto const synchronize = [&](std::size_t predecessor) -> void {
          edges.emplace(predecessor, step);
          barrier.source_stage_ |= scopes.at(predecessor).stage_;
          barrier.source_access_ |= scopes.at(predecessor).access_;
        };
        if (!cell.initialized_) {
          barrier.present_ = true;
          if (access == vkexec::resource_access::read && scope.layout_ == cell.layout_) {
            cell.readers_.push_back(step);
          } else {
            cell.anchor_ = step;
          }
        } else if (access == vkexec::resource_access::read && cell.layout_ == scope.layout_) {
          if (cell.anchor_) {
            edges.emplace(*cell.anchor_, step);
            if (accesses.at(*cell.anchor_) != vkexec::resource_access::read) {
              barrier.present_ = true;
              synchronize(*cell.anchor_);
            }
          }
          cell.readers_.push_back(step);
        } else {
          barrier.present_ = true;
          if (!cell.readers_.empty()) {
            for (auto const reader : cell.readers_) { synchronize(reader); }
          } else if (cell.anchor_) {
            synchronize(*cell.anchor_);
          }
          cell.anchor_ = step;
          cell.readers_.clear();
          if (access == vkexec::resource_access::read) { cell.readers_.push_back(step); }
        }
        if (barrier.present_) {
          barrier.old_layout_ = cell.layout_;
          barrier.new_layout_ = scope.layout_;
        }
        cell.layout_ = scope.layout_;
        cell.initialized_ = true;
      }
    }
  }
  auto const plan = std::move(tracker).finish();
  std::set<std::pair<std::size_t, std::size_t>> const actual_edges{ plan.dependencies_.begin(),
    plan.dependencies_.end() };
  REQUIRE(actual_edges == edges);
  REQUIRE(actual_edges.size() == plan.dependencies_.size());
  for (std::size_t step{}; step < operation_count; ++step) {
    INFO("step " << step << ", seed " << seed);
    std::array<cell_barrier, cell_count> actual{};
    for (auto const &barrier : plan.steps_.at(step).images_before_) {
      REQUIRE(barrier.image_ == image);
      REQUIRE(barrier.range_.levelCount != 0);
      REQUIRE(barrier.range_.layerCount != 0);
      REQUIRE(barrier.range_.baseMipLevel + barrier.range_.levelCount <= extent);
      REQUIRE(barrier.range_.baseArrayLayer + barrier.range_.layerCount <= extent);
      REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_stage_ == scopes.at(step).stage_);
      REQUIRE(barrier.dst_access_ == scopes.at(step).access_);
      for (std::size_t aspect{}; aspect < aspects.size(); ++aspect) {
        if ((barrier.range_.aspectMask & aspects.at(aspect)) == 0) { continue; }
        for (auto mip = barrier.range_.baseMipLevel; mip < barrier.range_.baseMipLevel + barrier.range_.levelCount;
          ++mip) {
          for (auto layer = barrier.range_.baseArrayLayer;
            layer < barrier.range_.baseArrayLayer + barrier.range_.layerCount;
            ++layer) {
            auto &cell = actual.at(cell_index(aspect, mip, layer));
            REQUIRE_FALSE(cell.present_);
            cell = cell_barrier{ .present_ = true,
              .old_layout_ = barrier.old_layout_,
              .new_layout_ = barrier.new_layout_,
              .source_stage_ = barrier.src_stage_,
              .source_access_ = barrier.src_access_ };
          }
        }
      }
    }
    for (std::size_t index{}; index < cell_count; ++index) {
      INFO("cell " << index);
      auto const &observed = actual.at(index);
      auto const &wanted = expected.at(step).at(index);
      REQUIRE(observed.present_ == wanted.present_);
      REQUIRE(observed.old_layout_ == wanted.old_layout_);
      REQUIRE(observed.new_layout_ == wanted.new_layout_);
      REQUIRE(observed.source_stage_ == wanted.source_stage_);
      REQUIRE(observed.source_access_ == wanted.source_access_);
    }
  }
}

TEST_CASE("image region merging keeps distinct reader frontiers and owners", "[vkexec][pass][ranges]")
{
  using vkexec::detail::image_region_state;
  using vkexec::detail::merge_image_regions;
  using vkexec::detail::normalize;
  using vkexec::detail::tracked_image;

  auto const first = normalize(range());
  auto const second = normalize(range(next));
  REQUIRE(first.has_value());
  REQUIRE(second.has_value());
  tracked_image const reader{ .access_ = vkexec::resource_access::read,
    .scope_ = { .stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access_ = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    .step_ = first_step,
    .family_ = family };
  std::vector<image_region_state> regions{ image_region_state{ .region_ = *first,
                                             .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                             .family_ = family,
                                             .accesses_ = { .anchor_ = std::nullopt, .readers_ = { reader } } },
    image_region_state{ .region_ = *second,
      .layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .family_ = family,
      .accesses_ = { .anchor_ = std::nullopt, .readers_ = { reader } } } };
  SECTION("different reader step") { regions.back().accesses_.readers_.front().step_ = second_step; }
  SECTION("different stage")
  { regions.back().accesses_.readers_.front().scope_.stage_ = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; }
  SECTION("different access mask")
  { regions.back().accesses_.readers_.front().scope_.access_ = VK_ACCESS_2_SHADER_STORAGE_READ_BIT; }
  SECTION("different owner") { regions.back().family_ = other_family; }
  SECTION("different layout") { regions.back().layout_ = VK_IMAGE_LAYOUT_GENERAL; }
  SECTION("different anchor") { regions.back().accesses_.anchor_ = reader; }
  merge_image_regions(regions);
  REQUIRE(regions.size() == two_barriers);
}

TEST_CASE("registered image extent eliminates empty remaining-range tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  auto const remaining = range(base, VK_REMAINING_MIP_LEVELS, base, VK_REMAINING_ARRAY_LAYERS);
  REQUIRE(
    tracker.use(vkexec::uses(vkexec::image_extent{ .image_ = image, .mip_levels_ = extent, .array_layers_ = extent },
                  vkexec::write(image, remaining, vkexec::image_usage::storage_compute)),
      first_step,
      family));
  REQUIRE(tracker.use(
    vkexec::read(image, range(base, extent, base, extent), vkexec::image_usage::sampled_compute), second_step, family));
  REQUIRE(tracker.use(vkexec::write(image, remaining, vkexec::image_usage::storage_compute), third_step, family));
  REQUIRE(tracker.region_counts().images_ == one_barrier);
  REQUIRE_FALSE(
    tracker.use(vkexec::read(image, range(extent), vkexec::image_usage::sampled_compute), fourth_step, family));
  REQUIRE_FALSE(tracker.use(
    vkexec::read(image, range(base, one, extent), vkexec::image_usage::sampled_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(third_step).images_before_.size() == one_barrier);
  require_range(plan.steps_.at(third_step).images_before_.front().range_, range(base, extent, base, extent));
  REQUIRE(plan.steps_.at(fourth_step).images_before_.empty());
}

TEST_CASE("concurrent images retain layout dependencies without ownership transfers", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.register_extent(vkexec::image_extent{
    .image_ = image, .mip_levels_ = extent, .array_layers_ = one, .sharing_mode_ = VK_SHARING_MODE_CONCURRENT }));
  REQUIRE(
    tracker.use(vkexec::write(image, range(base, extent), vkexec::image_usage::storage_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(image, range(next), vkexec::image_usage::sampled_compute), second_step, other_family));
  REQUIRE(tracker.use(vkexec::read(image, range(next), vkexec::image_usage::sampled_fragment), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, second_step, third_step));
  REQUIRE(plan.steps_.at(second_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(plan.steps_.at(second_step).images_before_.front().new_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  for (auto const &step : plan.steps_) {
    REQUIRE(step.images_after_.empty());
    for (auto const &barrier : step.images_before_) {
      REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
    }
  }
}

#if defined(VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION) && VKEXEC_HAS_EXCEPTIONS
// VKEXEC_HAS_EXCEPTIONS comes from <vkexec/config.hpp> (compiler unwind / __cpp_exceptions).
TEST_CASE("uses batch rolls back when image barrier generation throws before insert", "[vkexec][pass][ranges]")
{
  char existing_storage{};
  char created_storage{};
  auto *const existing = fake_image(&existing_storage);
  auto *const created = fake_image(&created_storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(existing, range(base), vkexec::image_usage::storage_compute), first_step, family));
  vkexec::detail::resource_allocation_fault::arm(1);
  REQUIRE_THROWS_AS(
    tracker.use(
      vkexec::uses(vkexec::write(created, range(base), vkexec::image_usage::storage_compute)), second_step, family),
    std::bad_alloc);
  vkexec::detail::resource_allocation_fault::disarm();
  REQUIRE(tracker.region_counts().images_ == one_barrier);
  REQUIRE(tracker.use(vkexec::write(created, range(base), vkexec::image_usage::storage_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_before_.size() == one_barrier);
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == one_barrier);
  REQUIRE(plan.dependencies_.empty());
}

TEST_CASE("uses batch rolls back when image insertion throws after barriers", "[vkexec][pass][ranges]")
{
  char existing_storage{};
  char created_storage{};
  auto *const existing = fake_image(&existing_storage);
  auto *const created = fake_image(&created_storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(existing, range(base), vkexec::image_usage::storage_compute), first_step, family));
  // First checkpoint allows barrier generation.
  // Second checkpoint throws before tracked-image insertion.
  vkexec::detail::resource_allocation_fault::arm(2);
  REQUIRE_THROWS_AS(
    tracker.use(
      vkexec::uses(vkexec::write(created, range(base), vkexec::image_usage::storage_compute)), second_step, family),
    std::bad_alloc);
  REQUIRE(vkexec::detail::resource_allocation_fault::remaining_ == 0);
  vkexec::detail::resource_allocation_fault::disarm();
  REQUIRE(tracker.region_counts().images_ == one_barrier);
  REQUIRE(tracker.use(vkexec::write(created, range(base), vkexec::image_usage::storage_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_before_.size() == one_barrier);
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == one_barrier);
  REQUIRE(plan.image_uses_.size() == two_barriers);
}

#endif

// NOLINTEND(readability-function-cognitive-complexity)
