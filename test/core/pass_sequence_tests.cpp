#include "test_helpers.hpp"
#include "vkexec/detail/pass_steps.hpp"
#include "vkexec/submit_scope.hpp"

#include <utility>
#include <vkexec/barrier.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/result.hpp>

#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <semaphore>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace {
constexpr int one_completion = 1;
constexpr int max_completions = 16;
constexpr int barrier_marker = 9;
constexpr int recording_iterations = 7;
constexpr auto completion_timeout = std::chrono::seconds(5);

struct terminal_counts
{
  std::atomic<int> values_{ 0 };
  std::atomic<int> errors_{ 0 };
  std::atomic<int> stopped_{ 0 };
  std::atomic<int> completions_{ 0 };
  std::counting_semaphore<max_completions> done_{ 0 };

  auto signal(std::atomic<int> &counter) noexcept -> void
  {
    counter.fetch_add(1, std::memory_order_relaxed);
    if (completions_.fetch_add(1, std::memory_order_acq_rel) != 0) { std::terminate(); }
    done_.release();
  }

  [[nodiscard]] auto wait() -> bool { return done_.try_acquire_for(completion_timeout); }
  [[nodiscard]] auto exactly_one() const noexcept -> bool
  { return completions_.load(std::memory_order_acquire) == one_completion; }
};

struct recording_receiver
{
  using receiver_concept = stdexec::receiver_t;

  terminal_counts *counts_{ nullptr };
  stdexec::inplace_stop_token token_;

  auto set_value() const && noexcept -> void { counts_->signal(counts_->values_); }
  auto set_error(vkexec::error const & /*error*/) const && noexcept -> void { counts_->signal(counts_->errors_); }
  auto set_stopped() const && noexcept -> void { counts_->signal(counts_->stopped_); }

  [[nodiscard]] auto get_env() const noexcept -> decltype(stdexec::prop{ stdexec::get_stop_token, token_ })
  { return stdexec::prop{ stdexec::get_stop_token, token_ }; }
};
}// namespace

TEST_CASE("ordered sequence records passes around an explicit barrier", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  std::vector<int> order;
  auto step = [&](int value) -> auto {
    return vkexec::custom_pass([&, value](VkCommandBuffer) -> void { order.push_back(value); });
  };
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::on_queue(ctx->compute_queue_ref()) | step(1)
              | vkexec::barrier::compute_to_compute() | step(2) | step(3);
  CHECK(order.empty());
  auto result = vkexec::test::sync_wait_sender(std::move(work));
  REQUIRE(vkexec::test::sync_wait_completed(result));
  CHECK(order == std::vector<int>{ 1, 2, 3 });
}

TEST_CASE("explicit barrier callback records between surrounding passes", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  std::vector<int> order;
  auto step = [&](int value) -> auto {
    return vkexec::custom_pass([&, value](VkCommandBuffer) -> void { order.push_back(value); });
  };
  auto barrier = vkexec::custom_pass([&](VkCommandBuffer cmd) -> vkexec::status {
    order.push_back(barrier_marker);
    return vkexec::barrier::compute_to_compute(*ctx, cmd);
  });
  auto work = stdexec::schedule(ctx->get_scheduler()) | step(1) | barrier | step(2) | step(3);
  auto result = vkexec::test::sync_wait_sender(std::move(work));
  REQUIRE(vkexec::test::sync_wait_completed(result));
  CHECK(order == std::vector<int>{ 1, barrier_marker, 2, 3 });
}

TEST_CASE("runtime recording loop is lazy and when_all runs both senders", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  std::atomic<int> recorded{};
  auto make = [&]() -> auto {
    return stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([&](VkCommandBuffer) -> void {
      for (int index = 0; index < recording_iterations; ++index) { recorded.fetch_add(1, std::memory_order_relaxed); }
    });
  };
  auto both = stdexec::when_all(make(), make());
  CHECK(recorded.load(std::memory_order_relaxed) == 0);
  auto result = vkexec::test::sync_wait_sender(std::move(both));
  REQUIRE(vkexec::test::sync_wait_completed(result));
  CHECK(recorded.load(std::memory_order_relaxed) == 2 * recording_iterations);
}

TEST_CASE("pre-start sequence cancellation records and submits nothing", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  terminal_counts counts;
  stdexec::inplace_stop_source source;
  source.request_stop();
  bool recorded = false;
  auto work =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([&](VkCommandBuffer) -> void { recorded = true; });
  auto operation =
    stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  CHECK_FALSE(recorded);
  CHECK(counts.stopped_.load() == 1);
  CHECK(counts.exactly_one());
}

TEST_CASE("after-GPU failure reports error and prevents later success callbacks", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  bool skipped = true;
  auto record = [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; };
  auto work =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      record, []() -> vkexec::status { return vkexec::fail(vkexec::errc::invalid_argument, "after-GPU failure"); }))
    | vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(record, [&]() -> void { skipped = false; }));
  auto result = vkexec::test::sync_wait_sender(std::move(work));
  REQUIRE(result.failed());
  CHECK(result.error_->detail_ == "after-GPU failure");
  CHECK(skipped);
}
