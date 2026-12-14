// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstdint>
#include <memory>
#include <stdexec/execution.hpp>
#include <tuple>// IWYU pragma: keep
#include <type_traits>// IWYU pragma: keep
#include <utility>
#include <vector>// IWYU pragma: keep
#include <vulkan/vulkan_core.h>

#include "scheduler_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/barrier.hpp"
#include "vkexec/context.hpp"
#include "vkexec/detail/pass_types.hpp"
#include "vkexec/detail/sender_expr.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/queue_submit.hpp"// IWYU pragma: keep
#include "vkexec/scheduler.hpp"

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

namespace {
template<class Callable>
concept recordable = requires(Callable &&callable) { vkexec::record(std::forward<Callable>(callable)); };

struct move_only_recorder
{
  std::unique_ptr<int> input_;
  int *output_;

  auto operator()(VkCommandBuffer /*cmd*/) & -> void
  {
    *output_ = *input_;
    input_.reset();
  }
};
}// namespace

TEST_CASE("record requires a native lvalue callback and a Vulkan predecessor", "[vkexec][scheduler]")
{
  using native_callback = decltype([](VkCommandBuffer /*cmd*/) -> void {});
  using nonvoid_callback = decltype([](VkCommandBuffer /*cmd*/) -> int { return 0; });
  using wrong_argument = decltype([]() -> void {});
  using closure = decltype(vkexec::record(native_callback{}));
  STATIC_REQUIRE(recordable<native_callback>);
  STATIC_REQUIRE_FALSE(recordable<nonvoid_callback>);
  STATIC_REQUIRE_FALSE(recordable<wrong_argument>);
  STATIC_REQUIRE_FALSE(recordable<move_only_recorder &>);
  STATIC_REQUIRE(pipeable_with<vkexec::schedule_sender, closure>);
  STATIC_REQUIRE_FALSE(pipeable_with<decltype(stdexec::just()), closure>);
  STATIC_REQUIRE(stdexec::scheduler<vkexec::scheduler>);
}

TEST_CASE("record executes a move-only lvalue callable after rvalue connection", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  constexpr int expected = 42;
  int observed{};
  auto work = stdexec::schedule(ctx->get_scheduler())
              | vkexec::record(move_only_recorder{ .input_ = std::make_unique<int>(expected), .output_ = &observed });
  STATIC_REQUIRE_FALSE(std::copy_constructible<decltype(work)>);
  auto const completed = stdexec::sync_wait(std::move(work));
  REQUIRE(completed.has_value());
  CHECK(observed == expected);
}

TEST_CASE("record preserves explicit queue identity across a then boundary", "[vkexec][scheduler]")
{
  vkexec::scheduler const compute{ nullptr };
  constexpr std::uint32_t alternate_family = 7;
  vkexec::queue_ref const alternate{ .queue_ = VK_NULL_HANDLE, .family_ = alternate_family };
  auto const native = vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
  auto first = stdexec::schedule(compute) | vkexec::on_queue(alternate) | native;
  auto lowered_first = stdexec::transform_sender(first, stdexec::env<>{});
  auto host = std::move(first) | stdexec::then([]() noexcept -> void {});

  auto const selected = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(host));
  auto const expected = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(lowered_first));
  CHECK(selected == expected);
  CHECK(selected != compute);
  auto next = std::move(host) | native;
  auto const env = stdexec::env<>{};
  // pass.hpp includes the implementation tail after declaring the sender types.
  // NOLINTBEGIN(misc-include-cleaner)
  auto chain =
    vkexec::detail::collect_pass_chain(vkexec::detail::normalize_vkexec_expression(std::move(next), env), env);
  // NOLINTEND(misc-include-cleaner)
  REQUIRE(chain.queue_.has_value());
  CHECK(chain.queue_->family_ == alternate_family);
}

TEST_CASE("lowered recording advertises the queue reselected after then", "[vkexec][scheduler]")
{
  vkexec::scheduler const compute{ nullptr };
  constexpr std::uint32_t alternate_family = 7;
  vkexec::queue_ref const alternate{ .queue_ = VK_NULL_HANDLE, .family_ = alternate_family };
  auto const native = vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
  auto work = stdexec::schedule(compute) | native | stdexec::then([]() noexcept -> void {})
              | vkexec::on_queue(alternate) | native;
  auto const expected = vkexec::detail::scheduler_access::make({}, alternate);
  CHECK(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(work)) == expected);

  auto lowered = stdexec::transform_sender(std::move(work), stdexec::env<>{});
  auto selected = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(lowered));
  CHECK(selected == expected);
  CHECK(selected != compute);
}

TEST_CASE("let_value does not establish a recording queue for following adaptors", "[vkexec][scheduler]")
{
  vkexec::scheduler const compute{ nullptr };
  constexpr std::uint32_t alternate_family = 7;
  vkexec::queue_ref const alternate{ .queue_ = VK_NULL_HANDLE, .family_ = alternate_family };
  auto const native = vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
  auto ambiguous = stdexec::schedule(compute) | stdexec::let_value([=]() -> auto {
    return stdexec::schedule(compute) | vkexec::on_queue(alternate) | native;
  });
  auto with_host = std::move(ambiguous) | stdexec::then([]() noexcept -> void {});
  using direct = decltype(ambiguous);
  using after_then = decltype(with_host);
  STATIC_REQUIRE(vkexec::vkexec_predecessor<direct>);
  STATIC_REQUIRE(vkexec::vkexec_predecessor<after_then>);
  STATIC_REQUIRE_FALSE(vkexec::detail::record_queue_is_known<direct>());
  STATIC_REQUIRE_FALSE(vkexec::detail::record_queue_is_known<after_then>());

  auto explicit_queue = std::move(with_host) | stdexec::continues_on(compute);
  auto record_after_transfer = std::move(explicit_queue) | native;
  auto const result = vkexec::test::sync_wait_sender(std::move(record_after_transfer));
  REQUIRE(result.failed());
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
