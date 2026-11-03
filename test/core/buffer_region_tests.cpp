// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "vkexec/detail/resource_state_tracker_helpers.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier_params.hpp>
#include <vkexec/config.hpp>
#include <vkexec/detail/resource_state_tracker.hpp>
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
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {

constexpr VkDeviceSize range_begin = 0;
constexpr VkDeviceSize quarter = 128;
constexpr VkDeviceSize middle = 256;
constexpr VkDeviceSize three_quarters = 384;
constexpr VkDeviceSize end = 512;
constexpr std::size_t first_step = 0;
constexpr std::size_t second_step = 1;
constexpr std::size_t third_step = 2;
constexpr std::size_t fourth_step = 3;
constexpr std::size_t step_count = 4;
constexpr std::size_t one_barrier = 1;
constexpr std::size_t two_barriers = 2;
constexpr std::uint32_t family = 0;
constexpr std::uint32_t other_family = 1;

[[nodiscard]] auto fake_buffer(void *storage) -> VkBuffer { return static_cast<VkBuffer>(storage); }

[[nodiscard]] auto has_edge(vkexec::detail::resource_sync_plan const &plan, std::size_t source, std::size_t destination)
  -> bool
{ return std::ranges::find(plan.dependencies_, std::pair{ source, destination }) != plan.dependencies_.end(); }

auto require_range(vkexec::buffer_barrier_params const &barrier, VkDeviceSize offset, VkDeviceSize size) -> void
{
  REQUIRE(barrier.offset_ == offset);
  REQUIRE(barrier.size_ == size);
}

}// namespace

TEST_CASE("disjoint buffer uses remain independent including within one pass", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  for (auto const access : { vkexec::resource_access::read, vkexec::resource_access::write }) {
    vkexec::detail::resource_state_tracker tracker{ step_count };
    vkexec::buffer_use use{ .buffer_ = buffer,
      .offset_ = range_begin,
      .size_ = quarter,
      .usage_ = vkexec::buffer_usage::storage_compute,
      .access_ = access };
    REQUIRE(tracker.use(use, first_step, family));
    use.offset_ = middle;
    REQUIRE(tracker.use(use, first_step, family));
    use.offset_ = three_quarters;
    REQUIRE(tracker.use(use, second_step, other_family));
    auto const plan = std::move(tracker).finish();
    REQUIRE(plan.dependencies_.empty());
    for (auto const &step : plan.steps_) {
      REQUIRE(step.buffers_before_.empty());
      REQUIRE(step.buffers_after_.empty());
    }
  }
}

TEST_CASE("partial buffer read synchronizes only previously written bytes", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(buffer, range_begin, middle, vkexec::buffer_usage::transfer_destination), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_compute), second_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, quarter, vkexec::buffer_usage::transfer_source), third_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, middle, quarter, vkexec::buffer_usage::storage_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  REQUIRE(has_edge(plan, second_step, fourth_step));
  REQUIRE_FALSE(has_edge(plan, first_step, fourth_step));
  REQUIRE(plan.steps_.at(second_step).buffers_before_.size() == one_barrier);
  auto const &barrier = plan.steps_.at(second_step).buffers_before_.front();
  require_range(barrier, quarter, quarter);
  REQUIRE(barrier.src_access_ == VK_ACCESS_2_TRANSFER_WRITE_BIT);
  REQUIRE(barrier.dst_access_ == VK_ACCESS_2_UNIFORM_READ_BIT);
  require_range(plan.steps_.at(third_step).buffers_before_.front(), range_begin, quarter);
  require_range(plan.steps_.at(fourth_step).buffers_before_.front(), middle, quarter);
}

TEST_CASE("a contained write preserves both outer buffer frontiers", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(
    vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::transfer_destination), second_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, quarter, vkexec::buffer_usage::transfer_source), third_step, family));
  REQUIRE(tracker.use(
    vkexec::read(buffer, three_quarters, quarter, vkexec::buffer_usage::transfer_source), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE(has_edge(plan, first_step, fourth_step));
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  REQUIRE_FALSE(has_edge(plan, second_step, fourth_step));
  require_range(plan.steps_.at(second_step).buffers_before_.front(), quarter, middle);
}

TEST_CASE("a spanning write joins every overlapping buffer reader", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, middle, vkexec::buffer_usage::uniform_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::transfer_source), second_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, middle, middle, vkexec::buffer_usage::uniform_fragment), third_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, fourth_step));
  REQUIRE(has_edge(plan, second_step, fourth_step));
  REQUIRE(has_edge(plan, third_step, fourth_step));
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  auto const &barriers = plan.steps_.at(fourth_step).buffers_before_;
  REQUIRE(barriers.size() == step_count);
  REQUIRE(barriers.at(second_step).src_access_ == (VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));
  REQUIRE(barriers.at(third_step).src_access_ == (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT));
}

TEST_CASE("partial ownership transfer leaves disjoint buffer ownership intact", "[vkexec][pass][ranges]")
{
  char storage{};
  vkexec::detail::resource_state_tracker tracker{ step_count };
  auto *const buffer = fake_buffer(&storage);
  REQUIRE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end }));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(
    vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_compute), second_step, other_family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, quarter, vkexec::buffer_usage::uniform_compute), third_step, family));
  REQUIRE(tracker.use(
    vkexec::read(buffer, three_quarters, VK_WHOLE_SIZE, vkexec::buffer_usage::uniform_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).buffers_after_.size() == one_barrier);
  auto const &release = plan.steps_.at(first_step).buffers_after_.front();
  auto const &acquire = plan.steps_.at(second_step).buffers_before_.front();
  require_range(release, quarter, middle);
  require_range(acquire, release.offset_, release.size_);
  REQUIRE(release.src_queue_family_ == family);
  REQUIRE(release.dst_queue_family_ == other_family);
  REQUIRE(acquire.src_queue_family_ == release.src_queue_family_);
  REQUIRE(acquire.dst_queue_family_ == release.dst_queue_family_);
  REQUIRE(release.dst_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(acquire.src_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(plan.steps_.at(third_step).buffers_before_.front().src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
  require_range(plan.steps_.at(fourth_step).buffers_before_.front(), three_quarters, quarter);
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  REQUIRE_FALSE(has_edge(plan, second_step, fourth_step));
}

TEST_CASE("partial ownership release joins and includes all relevant reader scopes", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::uniform_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::transfer_source), second_step, family));
  REQUIRE(tracker.use(
    vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::storage_compute), third_step, other_family));
  REQUIRE(tracker.use(
    vkexec::write(buffer, range_begin, quarter, vkexec::buffer_usage::storage_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, first_step, fourth_step));
  REQUIRE(has_edge(plan, second_step, fourth_step));
  REQUIRE_FALSE(has_edge(plan, third_step, fourth_step));
  auto const &release = plan.steps_.at(second_step).buffers_after_.front();
  require_range(release, quarter, middle);
  REQUIRE(release.src_stage_ == (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT));
  REQUIRE(release.src_access_ == (VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));
}

TEST_CASE("invalid buffer declarations leave all earlier regions intact", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(buffer, range_begin, quarter, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, middle, quarter, vkexec::buffer_usage::storage_compute), second_step, family));
  // The first intersection would succeed; the later intersection conflicts in this step.
  REQUIRE_FALSE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::uniform_compute), second_step, family));
  REQUIRE_FALSE(
    tracker.use(vkexec::read(buffer, range_begin, 0, vkexec::buffer_usage::uniform_compute), third_step, family));
  REQUIRE_FALSE(tracker.use(
    vkexec::read(
      buffer, std::numeric_limits<VkDeviceSize>::max() - quarter, middle, vkexec::buffer_usage::uniform_compute),
    third_step,
    family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::uniform_compute), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).buffers_before_.empty());
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
  REQUIRE(plan.steps_.at(third_step).buffers_before_.size() == two_barriers);
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE(has_edge(plan, second_step, third_step));
}

TEST_CASE("compatible same-pass buffer reads retain every usage scope", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, middle, vkexec::buffer_usage::uniform_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::transfer_source), first_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, quarter, quarter, vkexec::buffer_usage::storage_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  auto const &barrier = plan.steps_.at(second_step).buffers_before_.front();
  require_range(barrier, quarter, quarter);
  REQUIRE(barrier.src_access_ == (VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));
}

TEST_CASE("identical adjacent buffer states merge before subsequent use", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(buffer, range_begin, quarter, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, quarter, quarter, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, middle, vkexec::buffer_usage::uniform_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).buffers_before_.size() == one_barrier);
  require_range(plan.steps_.at(second_step).buffers_before_.front(), range_begin, middle);
}

TEST_CASE("buffer interval plans match a deterministic per-byte reference", "[vkexec][pass][ranges]")
{
  constexpr std::size_t address_space = 64;
  constexpr std::size_t operation_count = 192;
  constexpr std::uint32_t seed = 0xB0FFEEU;
  constexpr std::size_t access_kind_count = 3;
  constexpr std::array<vkexec::resource_access, access_kind_count> accesses{
    vkexec::resource_access::read, vkexec::resource_access::write, vkexec::resource_access::read_write
  };
  struct byte_state
  {
    std::optional<std::size_t> writer_;
    std::vector<std::size_t> readers_;
  };
  struct expected_barrier
  {
    bool present_{};
    VkPipelineStageFlags2 source_stage_{};
    VkAccessFlags2 source_access_{};
  };
  std::array<byte_state, address_space> bytes{};
  std::array<std::array<expected_barrier, address_space>, operation_count> expected{};
  std::array<vkexec::detail::usage_scope, operation_count> scopes{};
  std::set<std::pair<std::size_t, std::size_t>> edges;
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp,bugprone-random-generator-seed) -- deterministic replay
  std::mt19937 random{ seed };
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ operation_count };
  for (std::size_t step{}; step < operation_count; ++step) {
    auto const begin = random() % address_space;
    auto const length = std::size_t{ 1 } + (random() % (address_space - begin));
    auto const access = accesses.at(random() % accesses.size());
    auto const usage =
      (random() & 1U) == 0 ? vkexec::buffer_usage::storage_compute : vkexec::buffer_usage::storage_graphics;
    vkexec::buffer_use const use{ .buffer_ = buffer,
      .offset_ = static_cast<VkDeviceSize>(begin),
      .size_ = static_cast<VkDeviceSize>(length),
      .usage_ = usage,
      .access_ = access };
    scopes.at(step) = vkexec::detail::buffer_scope(use);
    REQUIRE(tracker.use(use, step, family));
    for (auto address = begin; address < begin + length; ++address) {
      auto &cell = bytes.at(address);
      auto &barrier = expected.at(step).at(address);
      auto const depend = [&](std::size_t predecessor) -> void {
        edges.emplace(predecessor, step);
        barrier.present_ = true;
        barrier.source_stage_ |= scopes.at(predecessor).stage_;
        barrier.source_access_ |= scopes.at(predecessor).access_;
      };
      if (access == vkexec::resource_access::read) {
        if (cell.writer_) { depend(*cell.writer_); }
        cell.readers_.push_back(step);
      } else {
        if (!cell.readers_.empty()) {
          for (auto const reader : cell.readers_) { depend(reader); }
        } else if (cell.writer_) {
          depend(*cell.writer_);
        }
        cell.writer_ = step;
        cell.readers_.clear();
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
    std::array<expected_barrier, address_space> actual{};
    REQUIRE(plan.steps_.at(step).buffers_after_.empty());
    for (auto const &barrier : plan.steps_.at(step).buffers_before_) {
      REQUIRE(barrier.buffer_ == buffer);
      REQUIRE(barrier.size_ != 0);
      REQUIRE(barrier.offset_ + barrier.size_ <= address_space);
      REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_stage_ == scopes.at(step).stage_);
      REQUIRE(barrier.dst_access_ == scopes.at(step).access_);
      for (auto address = barrier.offset_; address < barrier.offset_ + barrier.size_; ++address) {
        auto &cell = actual.at(address);
        REQUIRE_FALSE(cell.present_);
        cell.present_ = true;
        cell.source_stage_ = barrier.src_stage_;
        cell.source_access_ = barrier.src_access_;
      }
    }
    for (std::size_t address{}; address < address_space; ++address) {
      INFO("byte " << address);
      REQUIRE(actual.at(address).present_ == expected.at(step).at(address).present_);
      REQUIRE(actual.at(address).source_stage_ == expected.at(step).at(address).source_stage_);
      REQUIRE(actual.at(address).source_access_ == expected.at(step).at(address).source_access_);
    }
  }
}

TEST_CASE("registered buffer extent eliminates empty whole-size tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::uses(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end },
                        vkexec::write(buffer, vkexec::buffer_usage::storage_compute)),
    first_step,
    family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::uniform_compute), second_step, family));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), third_step, family));
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  REQUIRE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end }));
  REQUIRE_FALSE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = middle }));
  REQUIRE_FALSE(
    tracker.use(vkexec::read(buffer, end, VK_WHOLE_SIZE, vkexec::buffer_usage::uniform_compute), fourth_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(third_step).buffers_before_.size() == one_barrier);
  require_range(plan.steps_.at(third_step).buffers_before_.front(), range_begin, end);
  REQUIRE(plan.steps_.at(fourth_step).buffers_before_.empty());
}

TEST_CASE("buffer extent registration rejects late registration and out of bounds uses", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  SECTION("registration must precede accesses")
  {
    vkexec::detail::resource_state_tracker tracker{ step_count };
    REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, family));
    REQUIRE_FALSE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end }));
  }
  SECTION("registered bounds validate finite and whole ranges")
  {
    vkexec::detail::resource_state_tracker tracker{ step_count };
    REQUIRE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = middle }));
    REQUIRE_FALSE(
      tracker.use(vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::storage_compute), first_step, family));
    REQUIRE(tracker.region_counts().buffers_ == 0);
    REQUIRE(tracker.use(
      vkexec::write(buffer, quarter, VK_WHOLE_SIZE, vkexec::buffer_usage::storage_compute), first_step, family));
  }
}

TEST_CASE("concurrent buffers synchronize data without queue ownership transfers", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.register_extent(
    vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end, .sharing_mode_ = VK_SHARING_MODE_CONCURRENT }));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(
    vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_compute), second_step, other_family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_fragment), third_step, family));
  REQUIRE(tracker.use(
    vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::storage_compute), fourth_step, other_family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, first_step, third_step));
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
  REQUIRE(has_edge(plan, second_step, fourth_step));
  REQUIRE(has_edge(plan, third_step, fourth_step));
  for (auto const &step : plan.steps_) {
    REQUIRE(step.buffers_after_.empty());
    for (auto const &barrier : step.buffers_before_) {
      REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
      REQUIRE(barrier.dst_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
    }
  }
}

TEST_CASE("buffer splits preserve queue-specific source scopes", "[vkexec][pass][ranges]")
{
  char storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  auto *const buffer = fake_buffer(&storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(
    vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family, first_queue));
  REQUIRE(tracker.use(
    vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_compute), second_step, family, second_queue));
  REQUIRE(tracker.use(vkexec::read(buffer, range_begin, quarter, vkexec::buffer_usage::transfer_source),
    third_step,
    family,
    first_queue));
  REQUIRE(tracker.use(
    vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::storage_compute), fourth_step, family, first_queue));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, second_step, fourth_step));
  REQUIRE(plan.steps_.at(second_step).buffers_before_.front().src_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(plan.steps_.at(third_step).buffers_before_.front().src_stage_ == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  REQUIRE(plan.steps_.at(fourth_step).buffers_before_.front().src_stage_ == VK_PIPELINE_STAGE_2_NONE);
}

TEST_CASE("unregistered whole buffer uses reject finite splits of open tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), second_step, family));
  REQUIRE_FALSE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), third_step, family));
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(plan.steps_.at(third_step).buffers_before_.empty());
  REQUIRE_FALSE(has_edge(plan, second_step, third_step));
}

TEST_CASE("registered whole buffer uses clamp away empty open tails", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end }));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), second_step, family));
  REQUIRE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), third_step, family));
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, second_step, third_step));
  require_range(plan.steps_.at(third_step).buffers_before_.front(), range_begin, end);
  REQUIRE(plan.steps_.at(third_step).buffers_before_.front().size_ != VK_WHOLE_SIZE);
}

TEST_CASE("uses batch rolls back earlier declarations after a later conflict", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE_FALSE(
    tracker.use(vkexec::uses(vkexec::write(buffer, range_begin, quarter, vkexec::buffer_usage::storage_compute),
                  vkexec::write(buffer, range_begin, middle, vkexec::buffer_usage::storage_compute)),
      first_step,
      family));
  REQUIRE(tracker.region_counts().buffers_ == 0);
  REQUIRE(
    tracker.use(vkexec::read(buffer, range_begin, end, vkexec::buffer_usage::uniform_compute), first_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
  REQUIRE(plan.steps_.at(first_step).buffers_before_.empty());
}

TEST_CASE("unregistered finite buffer uses reject later whole-size extensions", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE_FALSE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), second_step, family));
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).buffers_before_.empty());
  REQUIRE_FALSE(has_edge(plan, first_step, second_step));
}

TEST_CASE("registered finite buffer uses accept later whole-size extensions", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(tracker.register_extent(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end }));
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), second_step, family));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), third_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(has_edge(plan, first_step, second_step));
  REQUIRE(has_edge(plan, second_step, third_step));
  require_range(plan.steps_.at(second_step).buffers_before_.front(), range_begin, end);
  require_range(plan.steps_.at(third_step).buffers_before_.front(), range_begin, end);
  REQUIRE(plan.steps_.at(second_step).buffers_before_.front().size_ != VK_WHOLE_SIZE);
}

TEST_CASE("uses batch rolls back extent registration after a later conflict", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE_FALSE(tracker.use(vkexec::uses(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = end },
                              vkexec::write(buffer, range_begin, quarter, vkexec::buffer_usage::storage_compute),
                              vkexec::write(buffer, range_begin, middle, vkexec::buffer_usage::storage_compute)),
    first_step,
    family));
  REQUIRE(tracker.region_counts().buffers_ == 0);
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE_FALSE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), second_step, family));
}

TEST_CASE("uses batch rolls back ownership-release barriers after a later conflict", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::write(buffer, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  REQUIRE_FALSE(tracker.use(vkexec::uses(vkexec::read(buffer, quarter, middle, vkexec::buffer_usage::uniform_compute),
                              vkexec::write(buffer, quarter, middle, vkexec::buffer_usage::storage_compute)),
    second_step,
    other_family));
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).buffers_after_.empty());
  REQUIRE(plan.steps_.at(second_step).buffers_before_.empty());
  REQUIRE(plan.dependencies_.empty());
}

#if defined(VKEXEC_ENABLE_ALLOCATION_FAULT_INJECTION) && VKEXEC_HAS_EXCEPTIONS
// VKEXEC_HAS_EXCEPTIONS comes from <vkexec/config.hpp> (compiler unwind / __cpp_exceptions).
TEST_CASE("uses batch rolls back when new buffer insertion throws", "[vkexec][pass][ranges]")
{
  char existing_storage{};
  char created_storage{};
  auto *const existing = fake_buffer(&existing_storage);
  auto *const created = fake_buffer(&created_storage);
  vkexec::detail::resource_state_tracker tracker{ step_count };
  REQUIRE(
    tracker.use(vkexec::write(existing, range_begin, end, vkexec::buffer_usage::storage_compute), first_step, family));
  vkexec::detail::resource_allocation_fault::arm(1);
  REQUIRE_THROWS_AS(tracker.use(vkexec::uses(vkexec::buffer_extent{ .buffer_ = created, .size_ = end },
                                  vkexec::write(created, range_begin, quarter, vkexec::buffer_usage::storage_compute)),
                      second_step,
                      family),
    std::bad_alloc);
  vkexec::detail::resource_allocation_fault::disarm();
  REQUIRE(tracker.region_counts().buffers_ == one_barrier);
  REQUIRE(
    tracker.use(vkexec::write(created, range_begin, end, vkexec::buffer_usage::storage_compute), second_step, family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).buffers_before_.empty());
  REQUIRE(plan.steps_.at(second_step).buffers_before_.empty());
  REQUIRE(plan.dependencies_.empty());
}
#endif

// NOLINTEND(readability-function-cognitive-complexity)
