#include "recording_steps.hpp"
// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "scheduler_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/config.hpp"
#include "vkexec/detail/submit_scope.hpp"
#include "vkexec/error.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/queue_context.hpp"
#include "vkexec/result.hpp"
#include "vkexec/scheduler.hpp"
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <semaphore>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <thread>
#include <utility>
#include <vulkan/vulkan_core.h>

TEST_CASE("schedule_sender advertises completion scheduler", "[vkexec][scheduler]")
{
  auto const sched = vkexec::detail::scheduler_access::make(nullptr);
  auto const sender = sched.schedule();

  auto const completion = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(sender));
  REQUIRE(completion == sched);
  REQUIRE(!vkexec::detail::scheduler_access::state(completion));
}

TEST_CASE("null schedule observes pre-requested stop", "[vkexec][scheduler]")
{
  stdexec::inplace_stop_source source;
  source.request_stop();
  auto sender = stdexec::write_env(stdexec::schedule(vkexec::detail::scheduler_access::make(nullptr)),
    stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto const waited = stdexec::sync_wait(std::move(sender));
  REQUIRE(!waited.has_value());
}

TEST_CASE("null schedule reports invalid argument", "[vkexec][scheduler]")
{
  auto outcome = vkexec::test::capture_sender_error(stdexec::schedule(vkexec::detail::scheduler_access::make(nullptr)));
  REQUIRE(outcome);
  REQUIRE(outcome->code_ == std::make_error_code(std::errc::invalid_argument));
}

TEST_CASE("null static pass sequence reports invalid argument", "[vkexec][scheduler][pass]")
{
  auto graph = stdexec::schedule(vkexec::detail::scheduler_access::make(nullptr))
               | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
  auto outcome = vkexec::test::capture_sender_error(graph);
  REQUIRE(outcome);
  REQUIRE(outcome->code_ == std::make_error_code(std::errc::invalid_argument));
}


TEST_CASE("schedule observes pre-requested stop", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  stdexec::inplace_stop_source source;
  source.request_stop();
  auto sender = stdexec::write_env(
    stdexec::schedule(ctx->get_scheduler()), stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto const waited = stdexec::sync_wait(std::move(sender));
  REQUIRE(!waited.has_value());
}

TEST_CASE("schedule observes stop while queued", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::promise<void> entered;
  auto entered_future = entered.get_future();
  std::atomic_bool release{ false };
  release_flag release_gate{ release };
  auto blocked = vkexec::detail::post_host(&*ctx, [&]() noexcept -> void {
    signal_promise(entered);
    release.wait(false, std::memory_order_acquire);
  });
  REQUIRE(blocked.has_value());
  auto const entered_status = entered_future.wait_for(std::chrono::seconds(5));
  if (entered_status != std::future_status::ready) { release_gate.release(); }
  REQUIRE(entered_status == std::future_status::ready);

  stdexec::inplace_stop_source source;
  std::atomic<int> outcome{ 0 };
  std::binary_semaphore completed{ 0 };
  auto sender = stdexec::write_env(
    stdexec::schedule(ctx->get_scheduler()), stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto operation = stdexec::connect(std::move(sender),
    schedule_outcome_receiver{
      .outcome_ = &outcome,
      .completed_ = &completed,
    });
  stdexec::start(operation);
  source.request_stop();
  release_gate.release();

  REQUIRE(completed.try_acquire_for(std::chrono::seconds(5)));
  REQUIRE(outcome.load() == 3);
}

TEST_CASE("compute submit scopes check out distinct pools and reuse released pools", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto first_result = vkexec::detail::submit_scope::open(*ctx);
  auto second_result = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(first_result.has_value());
  REQUIRE(second_result.has_value());
  auto first = vkexec::expected_take(first_result);
  auto second = vkexec::expected_take(second_result);
  REQUIRE(first.pool_ != second.pool_);
  auto *const released = first.pool_;
  REQUIRE(first.end_recording().has_value());
  first.release();
  auto third_result = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(third_result.has_value());
  auto third = vkexec::expected_take(third_result);
  REQUIRE(third.pool_ == released);
  REQUIRE(second.end_recording().has_value());
  REQUIRE(third.end_recording().has_value());
}

TEST_CASE("schedule completes on the context host agent", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();

  auto const caller = std::this_thread::get_id();
  auto const agent = vkexec::detail::context_access::host_agent_thread_id(*ctx);
  REQUIRE(agent != caller);

  std::thread::id completed_on{};
  auto waited = stdexec::sync_wait(stdexec::schedule(ctx->get_scheduler())
                                   | stdexec::then([&]() -> void { completed_on = std::this_thread::get_id(); }));
  REQUIRE(waited.has_value());

  REQUIRE(completed_on == agent);
  REQUIRE(completed_on != caller);
}

TEST_CASE("noexcept host task and nested post run on the host agent", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto const agent = vkexec::detail::context_access::host_agent_thread_id(*ctx);
  std::promise<void> completed;
  auto ready = completed.get_future();
  std::thread::id outer_thread{};
  std::thread::id inner_thread{};
  auto enqueued = vkexec::detail::post_host(&*ctx, [&]() noexcept -> void {
    outer_thread = std::this_thread::get_id();
    auto nested = vkexec::detail::post_host(&*ctx, [&]() noexcept -> void {
      inner_thread = std::this_thread::get_id();
      signal_promise(completed);
    });
    if (!nested) { signal_promise(completed); }
  });
  REQUIRE(enqueued.has_value());
  REQUIRE(ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  REQUIRE(outer_thread == agent);
  REQUIRE(inner_thread == agent);
}


TEST_CASE("starts_on runs the child on the context host agent", "[vkexec][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();

  auto const caller = std::this_thread::get_id();
  auto const agent = vkexec::detail::context_access::host_agent_thread_id(*ctx);

  std::thread::id ran_on{};
  auto waited = stdexec::sync_wait(stdexec::starts_on(
    ctx->get_scheduler(), stdexec::just() | stdexec::then([&]() -> void { ran_on = std::this_thread::get_id(); })));
  REQUIRE(waited.has_value());

  REQUIRE(ran_on == agent);
  REQUIRE(ran_on != caller);
}


// NOLINTEND(readability-function-cognitive-complexity)
