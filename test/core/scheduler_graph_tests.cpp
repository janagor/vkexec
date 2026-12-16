#include "scheduler_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/error.hpp"
#include "vkexec/record.hpp"
#include "vkexec/scheduler.hpp"
#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>
#include <tuple>
#include <utility>
#include <vulkan/vulkan_core.h>

TEST_CASE("fused recordings retain their queue scheduler across lowering", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto const sched = ctx->get_scheduler();
  auto first = stdexec::transform_sender(
    stdexec::schedule(sched) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}), stdexec::env<>{});
  auto second = stdexec::transform_sender(
    std::move(first) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}), stdexec::env<>{});

  STATIC_REQUIRE(std::tuple_size_v<decltype(second.steps_)> == 2);
  REQUIRE(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(second)) == sched);
}

TEST_CASE("copying a native recording retains independent callable state", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::vector<int> observed;
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::record([&observed, calls = 0](VkCommandBuffer /*cmd*/) mutable -> void { observed.push_back(++calls); });
  auto first = stdexec::sync_wait(graph);
  auto second = stdexec::sync_wait(graph);
  REQUIRE(first.has_value());
  REQUIRE(second.has_value());
  REQUIRE(observed == std::vector<int>{ 1, 1 });
}
