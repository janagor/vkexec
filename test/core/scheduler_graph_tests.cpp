// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "scheduler_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/bind_resources.hpp"
#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/pass_steps.hpp"
#include "vkexec/detail/pass_types.hpp"
#include "vkexec/error.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/pipeline.hpp"
#include "vkexec/queue_submit.hpp"
#include "vkexec/scheduler.hpp"
#include "vkexec/submit_scope.hpp"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <future>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>

TEST_CASE("queue affinity survives static graph composition", "[vkexec][pass]")
{
  constexpr std::uint32_t queue_family = 2U;
  vkexec::scheduler sched{ nullptr };
  auto const queue = vkexec::queue_ref{ .queue_ = VK_NULL_HANDLE, .family_ = queue_family };

  auto first = stdexec::transform_sender(stdexec::schedule(sched) | vkexec::on_queue(queue)
                                           | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{}),
    stdexec::env<>{});
  auto second = stdexec::transform_sender(
    std::move(first) | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{}), stdexec::env<>{});

  STATIC_REQUIRE(std::tuple_size_v<decltype(second.steps_)> == 2);
  REQUIRE(second.queue_.has_value());
  REQUIRE(second.queue_->family_ == queue.family_);
}

TEST_CASE("ordinary pass completion commit runs only after success", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  int commits = 0;
  auto successful =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::make_pass_adaptor(completion_commit_step{ .commits_ = &commits });
  auto success = vkexec::test::sync_wait_sender(std::move(successful));
  REQUIRE(vkexec::test::sync_wait_completed(success));
  REQUIRE(commits == 1);

  auto failing = stdexec::schedule(ctx->get_scheduler())
                 | vkexec::make_pass_adaptor(completion_commit_step{ .commits_ = &commits, .should_fail_ = true });
  auto failure = vkexec::test::sync_wait_sender(std::move(failing));
  REQUIRE(failure.failed());
  REQUIRE(commits == 1);

  stdexec::inplace_stop_source source;
  source.request_stop();
  auto cancelled = stdexec::write_env(
    stdexec::schedule(ctx->get_scheduler()) | vkexec::make_pass_adaptor(completion_commit_step{ .commits_ = &commits }),
    stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto stopped = vkexec::test::sync_wait_sender(std::move(cancelled));
  REQUIRE(vkexec::test::sync_wait_stopped(stopped));
  REQUIRE(commits == 1);
}

TEST_CASE("pass recording prefers the context-aware overload", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  int selected{};
  auto step = dual_record_pass_step{ .selected_ = &selected };
  vkexec::detail::pass_cleanup cleanup{};
  auto const info = vkexec::detail::recording_info(ctx->compute_queue_ref());

  REQUIRE(vkexec::detail::record_step(step, *ctx, VK_NULL_HANDLE, cleanup, info));
  REQUIRE(selected == dual_record_pass_step::context_signature);
}

TEST_CASE("static graph shares recording identity within a batch and changes it on replay", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto const queue = ctx->compute_queue_ref();
  vkexec::pass_recording_info first{};
  vkexec::pass_recording_info second{};
  auto make_graph = [&]() -> decltype(auto) {
    return stdexec::schedule(ctx->get_scheduler())
           | vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &first })
           | vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &second });
  };

  REQUIRE(vkexec::test::sync_wait_completed(vkexec::test::sync_wait_sender(make_graph())));
  REQUIRE(first.submission_id_ >= vkexec::detail::first_submission_id);
  REQUIRE(first.submission_id_ == second.submission_id_);
  REQUIRE(first.queue_.queue_ == queue.queue_);
  REQUIRE(first.queue_.family_ == queue.family_);

  auto const previous_id = first.submission_id_;
  REQUIRE(vkexec::test::sync_wait_completed(vkexec::test::sync_wait_sender(make_graph())));
  REQUIRE(first.submission_id_ != previous_id);
  REQUIRE(first.submission_id_ == second.submission_id_);
}


TEST_CASE("four-argument recording failure propagates from a graph", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::pass_recording_info observed{};
  int skipped{};
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &observed, .should_fail_ = true })
               | vkexec::make_pass_adaptor(counting_pass_step{ .record_count_ = &skipped });

  auto const result = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(result.failed());
  REQUIRE(result.error_.has_value());
  REQUIRE(result.error_.value().code_ == vkexec::make_error_code(vkexec::errc::invalid_argument));
  REQUIRE_FALSE(result.stopped_);
  REQUIRE(observed.submission_id_ >= vkexec::detail::first_submission_id);
  REQUIRE(skipped == 0);
}

TEST_CASE("copyable binding graphs defer mutable state to each operation", "[vkexec][pass]")
{
  vkexec::handles::compute_pipeline const pipe{};
  auto graph = stdexec::transform_sender(
    stdexec::schedule(vkexec::scheduler{ nullptr }) | vkexec::bind_resources(pipe, vkexec::resource_table{}),
    stdexec::env<>{});

  std::promise<void> first_completed;
  std::promise<void> second_completed;
  auto first = graph.connect(completion_probe_receiver{ .completed_ = &first_completed });
  auto second = graph.connect(completion_probe_receiver{ .completed_ = &second_completed });

  REQUIRE(std::get<0>(graph.steps_).state_ == nullptr);
  REQUIRE(std::get<0>(first.steps_).state_ == nullptr);
  REQUIRE(std::get<0>(second.steps_).state_ == nullptr);
}

TEST_CASE("static pass recording stops at the first failure", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  int first_count = 0;
  int failing_count = 0;
  int skipped_count = 0;
  std::tuple steps{
    counting_pass_step{ .record_count_ = &first_count, .should_fail_ = false },
    counting_pass_step{ .record_count_ = &failing_count, .should_fail_ = true },
    counting_pass_step{ .record_count_ = &skipped_count, .should_fail_ = false },
  };
  vkexec::detail::pass_cleanup cleanup{};

  auto recorded = vkexec::detail::record_static_steps(
    *ctx, VK_NULL_HANDLE, cleanup, steps, vkexec::detail::recording_info(ctx->compute_queue_ref()));

  REQUIRE_FALSE(recorded);
  REQUIRE(first_count == 1);
  REQUIRE(failing_count == 1);
  REQUIRE(skipped_count == 0);
}


// NOLINTEND(readability-function-cognitive-complexity)
