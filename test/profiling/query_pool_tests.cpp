#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/queue_context.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec_profiling/detail/profiler_state.hpp>
#include <vkexec_profiling/profile_event.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(!std::is_copy_constructible_v<vkexec::profiling::detail::query_allocation>);
static_assert(std::is_nothrow_move_constructible_v<vkexec::profiling::detail::query_allocation>);

TEST_CASE("query pairs stay exclusive until released", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  constexpr std::uint32_t queries_per_pool = 4;
  constexpr std::uint32_t max_regions = 2;
  constexpr std::uint32_t max_events = 2;
  auto state = std::make_shared<vkexec::profiling::detail::profiler_state>(
    ctx->device(),
    vkexec::profiling::profiler_options{ .queries_per_pool_ = queries_per_pool,
      .max_in_flight_regions_ = max_regions,
      .max_completed_events_ = max_events },
    [](VkPhysicalDevice physical) -> std::vector<VkQueueFamilyProperties> {
      std::uint32_t count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
      std::vector<VkQueueFamilyProperties> families(count);
      vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
      return families;
    }(ctx.physical_device()),
    1.0F);
  auto const queue = vkexec::detail::context_access::queue_info(*ctx);
  if (!state->supported(queue)) { SKIP("compute queue has no timestamp support"); }
  auto first = state->reserve(queue);
  auto second = state->reserve(queue);
  REQUIRE(first);
  REQUIRE(second);
  REQUIRE((first->page_->pool_ != second->page_->pool_ || first->first_query_ != second->first_query_));
  REQUIRE_FALSE(state->reserve(queue));
  auto const recycled_index = first->first_query_;
  first->release();
  auto recycled = state->reserve(queue);
  REQUIRE(recycled);
  REQUIRE(recycled->first_query_ == recycled_index);
  second->release();
  recycled->release();
}

TEST_CASE("query lease retains its allocator", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &count, families.data());
  auto state = std::make_shared<vkexec::profiling::detail::profiler_state>(
    ctx->device(), vkexec::profiling::profiler_options{}, std::move(families), 1.0F);
  auto const queue = vkexec::detail::context_access::queue_info(*ctx);
  if (!state->supported(queue)) { SKIP("compute queue has no timestamp support"); }
  auto lease = state->reserve(queue);
  REQUIRE(lease);
  auto retained = std::weak_ptr{ state };
  state.reset();
  REQUIRE_FALSE(retained.expired());
  lease->release();
  REQUIRE(retained.expired());
}

TEST_CASE("query pools expand without reusing in-flight pairs", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &count, families.data());
  constexpr std::uint32_t queries_per_pool = 2;
  constexpr std::uint32_t regions = 3;
  auto state = std::make_shared<vkexec::profiling::detail::profiler_state>(ctx->device(),
    vkexec::profiling::profiler_options{ .queries_per_pool_ = queries_per_pool, .max_in_flight_regions_ = regions },
    std::move(families),
    1.0F);
  auto const queue = vkexec::detail::context_access::queue_info(*ctx);
  if (!state->supported(queue)) { SKIP("compute queue has no timestamp support"); }
  auto first = state->reserve(queue);
  auto second = state->reserve(queue);
  auto third = state->reserve(queue);
  REQUIRE(first);
  REQUIRE(second);
  REQUIRE(third);
  REQUIRE(first->page_->pool_ != second->page_->pool_);
  REQUIRE(first->page_->pool_ != third->page_->pool_);
  REQUIRE(second->page_->pool_ != third->page_->pool_);
  auto *const first_pool = first->page_->pool_;
  first->release();
  second->release();
  third->release();
  auto reused = state->reserve(queue);
  REQUIRE(reused);
  REQUIRE(reused->page_->pool_ == first_pool);
}

TEST_CASE("transfer-only families cannot use command-buffer query reset", "[vkexec][profiling]")
{
  auto ctx = vkexec::test::require_context();
  VkQueueFamilyProperties transfer_family{};
  transfer_family.queueFlags = VK_QUEUE_TRANSFER_BIT;
  transfer_family.timestampValidBits = std::numeric_limits<std::uint64_t>::digits;
  auto state = vkexec::profiling::detail::profiler_state(ctx->device(), {}, { transfer_family }, 1.0F);
  auto const queue = vkexec::queue_ref{ .queue_ = ctx->queue(), .family_ = 0 };
  REQUIRE_FALSE(state.supported(queue));
  REQUIRE_FALSE(state.reserve(queue));
}

TEST_CASE("completed-event capacity is bounded", "[vkexec][profiling]")
{
  auto ctx = vkexec::test::require_context();
  constexpr std::uint32_t event_limit = 1;
  auto state =
    vkexec::profiling::detail::profiler_state(ctx->device(), { .max_completed_events_ = event_limit }, {}, 1.0F);
  state.publish(vkexec::profiling::profile_event{ .name_ = "first" });
  state.publish(vkexec::profiling::profile_event{ .name_ = "dropped" });
  REQUIRE(state.dropped_events() == 1);
  auto events = state.take_completed();
  REQUIRE(events.size() == event_limit);
  REQUIRE(events.front().name_ == "first");
  REQUIRE(state.take_completed().empty());
}

TEST_CASE("profiler rejects invalid query-pool options", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  REQUIRE_FALSE(vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device(), { .queries_per_pool_ = 1 }));
  REQUIRE_FALSE(
    vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device(), { .max_in_flight_regions_ = 0 }));
}
