// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <span>
#include <stdexec/execution.hpp>
#include <thread>
#include <tuple>// IWYU pragma: keep
#include <type_traits>// IWYU pragma: keep
#include <utility>
#include <vector>// IWYU pragma: keep
#include <vulkan/vulkan_core.h>

#include "scheduler_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/barrier.hpp"
#include "vkexec/context.hpp"
#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/pass_steps.hpp"
#include "vkexec/detail/pass_types.hpp"
#include "vkexec/detail/sender_expr.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/queue_submit.hpp"// IWYU pragma: keep
#include "vkexec/result.hpp"
#include "vkexec/scheduler.hpp"
#include "vkexec/submit_scope.hpp"

namespace vkexec {
struct domain;
}// namespace vkexec

TEST_CASE("schedule_sender advertises completion domain", "[vkexec][scheduler][domain]")
{
  vkexec::scheduler_env const env{};
  STATIC_REQUIRE(
    std::same_as<decltype(env.query(stdexec::get_completion_domain_t<stdexec::set_value_t>{})), vkexec::domain>);
  STATIC_REQUIRE(std::same_as<decltype(env.query(stdexec::get_domain_t{})), vkexec::domain>);

  vkexec::scheduler const sched{ nullptr };
  STATIC_REQUIRE(
    std::same_as<decltype(sched.query(stdexec::get_completion_domain_t<stdexec::set_value_t>{})), vkexec::domain>);
  STATIC_REQUIRE(std::same_as<decltype(sched.query(stdexec::get_domain_t{})), vkexec::domain>);
}

TEST_CASE("domain-only sender environment advertises vkexec domain", "[vkexec][scheduler][domain]")
{
  vkexec::detail::domain_env const env{};

  STATIC_REQUIRE(
    std::same_as<decltype(env.query(stdexec::get_completion_domain_t<stdexec::set_value_t>{})), vkexec::domain>);
  STATIC_REQUIRE(std::same_as<decltype(env.query(stdexec::get_domain_t{})), vkexec::domain>);
}

TEST_CASE("semantic pass expression preserves predecessor value completion scheduler", "[vkexec][scheduler]")
{
  vkexec::scheduler const sched{ nullptr };
  auto pred = sched.schedule() | stdexec::then([]() -> void {});
  auto const sndr = pred | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{ .x_ = 1 });

  STATIC_REQUIRE(stdexec::sender<decltype(sndr)>);
  auto const completion = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(sndr));
  REQUIRE(completion == sched);
}

TEST_CASE("pass closures compose independently from a sender", "[vkexec][scheduler]")
{
  vkexec::scheduler const sched{ nullptr };
  auto pipeline = vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{ .x_ = 1 })
                  | vkexec::barrier::compute_to_compute()
                  | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{ .x_ = 1 });
  auto sndr = sched.schedule() | pipeline;
  auto second = sched.schedule() | pipeline;
  STATIC_REQUIRE(stdexec::sender<decltype(sndr)>);
  STATIC_REQUIRE(vkexec::detail::is_sender_expr_v<decltype(sndr)>);
  STATIC_REQUIRE(std::same_as<vkexec::detail::expression_tag_t<decltype(sndr)>, vkexec::compute_pass_t>);
  auto lowered = stdexec::transform_sender(sndr, stdexec::env<>{});
  auto second_lowered = stdexec::transform_sender(second, stdexec::env<>{});
  REQUIRE(!lowered.state_);
  REQUIRE(!second_lowered.state_);
}

TEST_CASE("compute pass direct and pipe forms produce the same sender", "[vkexec][scheduler]")
{
  vkexec::scheduler const sched{ nullptr };
  auto direct = vkexec::compute_pass(sched.schedule(), vkexec::compute_bind{}, vkexec::dispatch{});
  auto piped = sched.schedule() | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{});

  STATIC_REQUIRE(std::same_as<decltype(direct), decltype(piped)>);
  STATIC_REQUIRE(vkexec::detail::is_sender_expr_v<decltype(direct)>);
  REQUIRE(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(direct))
          == stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(piped)));
}

TEST_CASE("semantic pass expressions fuse into one typed sequence", "[vkexec][scheduler]")
{
  vkexec::scheduler const sched{ nullptr };
  auto expr = sched.schedule() | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{})
              | vkexec::barrier::compute_to_compute()
              | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{});
  auto sndr = stdexec::transform_sender(expr, stdexec::env<>{});

  STATIC_REQUIRE(std::tuple_size_v<std::remove_cvref_t<decltype(sndr.steps_)>> == 3);
  REQUIRE(std::get<0>(sndr.steps_).bind_.pipeline_ == VK_NULL_HANDLE);
}

TEST_CASE("semantic pass expressions materialize across a then boundary", "[vkexec][scheduler]")
{
  using expr_t = decltype(stdexec::schedule(std::declval<vkexec::scheduler>()) | stdexec::then([]() noexcept -> void {})
                          | vkexec::make_pass_adaptor(std::declval<counting_pass_step>())
                          | vkexec::make_pass_adaptor(std::declval<counting_pass_step>()));

  STATIC_REQUIRE(stdexec::sender<expr_t>);
  using lowered_t = decltype(stdexec::transform_sender(std::declval<expr_t>(), stdexec::env<>{}));
  STATIC_REQUIRE(stdexec::sender<lowered_t>);
}


TEST_CASE("pass composition retains each concrete step type", "[vkexec][pass]")
{
  vkexec::scheduler const sched{ nullptr };

  auto graph = stdexec::transform_sender(
    stdexec::schedule(sched) | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{ .x_ = 1 }),
    stdexec::env<>{});
  STATIC_REQUIRE(vkexec::detail::is_pass_sequence_sender_v<decltype(graph)>);
  STATIC_REQUIRE(std::tuple_size_v<decltype(graph.steps_)> == 1);

  auto graph2 = stdexec::transform_sender(std::move(graph) | vkexec::barrier::compute_to_compute(), stdexec::env<>{});
  STATIC_REQUIRE(vkexec::detail::is_pass_sequence_sender_v<decltype(graph2)>);
  STATIC_REQUIRE(std::tuple_size_v<decltype(graph2.steps_)> == 2);
  STATIC_REQUIRE(!std::same_as<decltype(graph), decltype(graph2)>);

  auto graph3 = stdexec::transform_sender(
    std::move(graph2) | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{ .x_ = 1 }), stdexec::env<>{});
  STATIC_REQUIRE(vkexec::detail::is_pass_sequence_sender_v<decltype(graph3)>);
  STATIC_REQUIRE(std::tuple_size_v<decltype(graph3.steps_)> == 3);
  STATIC_REQUIRE(!std::same_as<decltype(graph2), decltype(graph3)>);
  REQUIRE(!graph3.state_);
}


// NOLINTEND(readability-function-cognitive-complexity)
