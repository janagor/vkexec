#include "graph_submission_reference.hpp"

#include <vkexec/detail/graph_submission_sync.hpp>
#include <vkexec/queue_submit.hpp>

#include <algorithm>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {

template<class Handle> [[nodiscard]] auto fake_handle(std::uintptr_t *storage) -> Handle
{
  if constexpr (std::is_pointer_v<Handle>) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test handle; never dereferenced
    return reinterpret_cast<Handle>(storage);
  } else {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- unique host address used as an opaque test handle
    return static_cast<Handle>(reinterpret_cast<std::uintptr_t>(storage));
  }
}

auto require_entries(std::span<vkexec::semaphore_submit const> actual,
  std::span<vkexec::semaphore_submit const> expected) -> void
{
  REQUIRE(actual.size() == expected.size());
  for (std::size_t index{}; index < actual.size(); ++index) {
    REQUIRE(actual.subspan(index).front().semaphore_ == expected.subspan(index).front().semaphore_);
    REQUIRE(actual.subspan(index).front().value_ == expected.subspan(index).front().value_);
    REQUIRE(actual.subspan(index).front().stage_ == expected.subspan(index).front().stage_);
  }
}

}// namespace

TEST_CASE("prepared graph synchronization matches edge-scanning reference", "[vkexec][pass][sync]")
{
  constexpr std::array sizes{ std::size_t{}, std::size_t{ 1 }, std::size_t{ 8 }, std::size_t{ 32 } };
  constexpr std::array shapes{ vkexec::test::submission_shape::linear,
    vkexec::test::submission_shape::independent,
    vkexec::test::submission_shape::fork_join,
    vkexec::test::submission_shape::dense,
    vkexec::test::submission_shape::fan_in,
    vkexec::test::submission_shape::mixed_queue };
  constexpr std::array modes{ false, true };
  for (auto const count : sizes) {
    for (auto const shape : shapes) {
      auto plan = vkexec::test::submission_plan(count, shape);
      if (shape == vkexec::test::submission_shape::dense) {
        for (auto &batch : plan.batches_) { std::ranges::reverse(batch.predecessors_); }
      }
      for (bool const timeline : modes) {
        auto const semaphore_count = timeline ? count : vkexec::detail::graph_dependency_count(plan);
        // Real, distinct host addresses make opaque test handles without Vulkan calls.
        std::vector<VkSemaphore> handles(semaphore_count);
        std::vector<std::uintptr_t> storage(semaphore_count);
        for (std::size_t index{}; index < semaphore_count; ++index) {
          handles.at(index) = fake_handle<VkSemaphore>(&storage.at(index));
        }
        for (bool const presentation : modes) {
          std::uintptr_t acquire_storage{};
          std::uintptr_t finished_storage{};
          vkexec::semaphore_submit const acquire{ .semaphore_ = fake_handle<VkSemaphore>(&acquire_storage),
            .stage_ = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT };
          vkexec::semaphore_submit const finished{ .semaphore_ = fake_handle<VkSemaphore>(&finished_storage) };
          auto const *wait = presentation ? &acquire : nullptr;
          auto const *signal = presentation ? &finished : nullptr;
          auto const reference = vkexec::test::reference_batch_sync(plan, handles, timeline, wait, signal);
          auto const prepared = vkexec::detail::prepare_batch_sync(plan, handles, timeline, wait, signal);
          CAPTURE(count, timeline, presentation);
          REQUIRE(prepared.wait_offsets_ == reference.wait_offsets_);
          REQUIRE(prepared.signal_offsets_ == reference.signal_offsets_);
          for (std::size_t batch{}; batch < count; ++batch) {
            require_entries(prepared.waits_for(batch), reference.waits_for(batch));
            require_entries(prepared.signals_for(batch), reference.signals_for(batch));
          }
        }
      }
    }
  }
}
