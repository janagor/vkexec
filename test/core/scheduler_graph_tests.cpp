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
#include "vkexec/resource_use.hpp"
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
  REQUIRE(second.step_queues_.size() == std::tuple_size_v<decltype(second.steps_)>);
  REQUIRE(second.step_queues_.at(0).has_value());
  REQUIRE(second.step_queues_.at(1).has_value());
  REQUIRE(second.step_queues_.at(0)->family_ == queue.family_);
  REQUIRE(second.step_queues_.at(1)->family_ == queue.family_);
}

TEST_CASE("on_queue marks subsequent static pass steps", "[vkexec][pass]")
{
  constexpr std::uint32_t graphics_family = 1U;
  constexpr std::uint32_t compute_family = 2U;
  vkexec::scheduler sched{ nullptr };
  auto const graphics = vkexec::queue_ref{ .queue_ = VK_NULL_HANDLE, .family_ = graphics_family };
  auto const compute = vkexec::queue_ref{ .queue_ = VK_NULL_HANDLE, .family_ = compute_family };

  auto graph = stdexec::transform_sender(stdexec::schedule(sched) | vkexec::on_queue(graphics)
                                           | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{})
                                           | vkexec::on_queue(compute)
                                           | vkexec::compute_pass(vkexec::compute_bind{}, vkexec::dispatch{}),
    stdexec::env<>{});

  STATIC_REQUIRE(std::tuple_size_v<decltype(graph.steps_)> == 2);
  REQUIRE(graph.step_queues_.size() == std::tuple_size_v<decltype(graph.steps_)>);
  REQUIRE(graph.step_queues_.at(0).has_value());
  REQUIRE(graph.step_queues_.at(1).has_value());
  REQUIRE(graph.step_queues_.at(0)->family_ == graphics.family_);
  REQUIRE(graph.step_queues_.at(1)->family_ == compute.family_);
  REQUIRE(graph.current_queue_.has_value());
  REQUIRE(graph.current_queue_->family_ == compute.family_);
}

TEST_CASE("dynamic pass graph accepts move-only steps", "[vkexec][pass]")
{
  constexpr int initial_value = 42;
  vkexec::scheduler sched{ nullptr };
  auto graph_builder = vkexec::dynamic_graph_builder{ sched };
  graph_builder.append(vkexec::make_pass_adaptor(move_only_pass_step{ initial_value }));
  auto graph = std::move(graph_builder).build();
  REQUIRE(graph.steps_.size() == 1);
}

TEST_CASE("pass recording forwards queue and batch identity through static and dynamic steps", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto const queue = ctx->compute_queue_ref();
  auto const info = vkexec::detail::recording_info(queue);
  auto const other_info = vkexec::detail::recording_info(queue);
  REQUIRE(info.submission_id_ == 0);
  REQUIRE(other_info.submission_id_ == 0);
  vkexec::pass_recording_info static_observed{};
  vkexec::pass_recording_info dynamic_observed{};
  auto static_steps = std::tuple{ informed_pass_step{ .observed_ = &static_observed } };
  std::vector<vkexec::detail::dynamic_pass_step> dynamic_steps;
  dynamic_steps.emplace_back(informed_pass_step{ .observed_ = &dynamic_observed });
  vkexec::detail::pass_cleanup cleanup{};

  REQUIRE(vkexec::detail::record_static_steps(*ctx, VK_NULL_HANDLE, cleanup, static_steps, info));
  REQUIRE(vkexec::detail::record_dynamic_steps(*ctx, VK_NULL_HANDLE, cleanup, dynamic_steps, info));
  REQUIRE(static_observed.queue_.queue_ == queue.queue_);
  REQUIRE(dynamic_observed.queue_.queue_ == queue.queue_);
  REQUIRE(static_observed.queue_.family_ == queue.family_);
  REQUIRE(dynamic_observed.queue_.family_ == queue.family_);
  REQUIRE(static_observed.submission_id_ == info.submission_id_);
  REQUIRE(dynamic_observed.submission_id_ == info.submission_id_);
  REQUIRE(info.ensure_submission_id() != other_info.ensure_submission_id());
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

TEST_CASE("dynamic graph forwards batch identity and explicit queue affinity", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto const compute = ctx->compute_queue_ref();
  auto const graphics = ctx->graphics_queue_ref();
  auto const other = graphics.queue_ == VK_NULL_HANDLE ? compute : graphics;
  vkexec::pass_recording_info first{};
  vkexec::pass_recording_info second{};
  vkexec::pass_recording_info third{};
  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append_queue(compute);
  graph_builder.append(vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &first }));
  graph_builder.append(vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &second }));
  graph_builder.append_queue(other);
  graph_builder.append(vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &third }));

  auto graph = std::move(graph_builder).build();
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  REQUIRE(first.submission_id_ >= vkexec::detail::first_submission_id);
  REQUIRE(first.submission_id_ == second.submission_id_);
  if (vkexec::detail::same_queue(compute, other)) {
    REQUIRE(first.submission_id_ == third.submission_id_);
  } else {
    REQUIRE(first.submission_id_ != third.submission_id_);
  }
  REQUIRE(first.queue_.queue_ == compute.queue_);
  REQUIRE(first.queue_.family_ == compute.family_);
  REQUIRE(third.queue_.queue_ == other.queue_);
  REQUIRE(third.queue_.family_ == other.family_);
}

TEST_CASE("independent DAG nodes receive distinct recording identities", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::pass_recording_info first{};
  vkexec::pass_recording_info second{};
  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append_queue(ctx->compute_queue_ref());
  (void)graph_builder.append_after({}, vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &first }));
  (void)graph_builder.append_after({}, vkexec::make_pass_adaptor(informed_pass_step{ .observed_ = &second }));

  auto graph = std::move(graph_builder).build();
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  REQUIRE(first.submission_id_ >= vkexec::detail::first_submission_id);
  REQUIRE(second.submission_id_ >= vkexec::detail::first_submission_id);
  REQUIRE(first.submission_id_ != second.submission_id_);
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

TEST_CASE("dynamic pass recording stops at first failure", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  int first_count = 0;
  int failing_count = 0;
  int skipped_count = 0;

  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append(
    vkexec::make_pass_adaptor(counting_pass_step{ .record_count_ = &first_count, .should_fail_ = false }));
  graph_builder.append(
    vkexec::make_pass_adaptor(counting_pass_step{ .record_count_ = &failing_count, .should_fail_ = true }));
  graph_builder.append(
    vkexec::make_pass_adaptor(counting_pass_step{ .record_count_ = &skipped_count, .should_fail_ = false }));

  vkexec::detail::pass_cleanup cleanup{};
  auto graph = std::move(graph_builder).build();
  auto recorded = vkexec::detail::record_dynamic_steps(
    *ctx, VK_NULL_HANDLE, cleanup, graph.steps_, vkexec::detail::recording_info(ctx->compute_queue_ref()));

  REQUIRE_FALSE(recorded);
  REQUIRE(first_count == 1);
  REQUIRE(failing_count == 1);
  REQUIRE(skipped_count == 0);
}


TEST_CASE("DAG dependencies complete across distinct queue handles", "[vkexec][pass][gpu][sync]")
{
  auto ctx = vkexec::test::require_context();
  auto const compute = ctx->compute_queue_ref();
  auto const graphics = ctx->graphics_queue_ref();
  if (graphics.queue_ == VK_NULL_HANDLE || graphics.queue_ == compute.queue_) {
    SKIP("default context has no distinct graphics queue; multi-queue GPU coverage unavailable");
  }

  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append_queue(compute);
  auto const source =
    graph_builder.append_after({}, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));
  std::array const source_dependency{ source };
  graph_builder.append_queue(graphics);
  auto const first_branch = graph_builder.append_after(
    source_dependency, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));
  auto const second_branch = graph_builder.append_after(
    source_dependency, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));
  std::array const branch_dependencies{ first_branch, second_branch };
  graph_builder.append_queue(compute);
  (void)graph_builder.append_after(
    branch_dependencies, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));

  auto graph = std::move(graph_builder).build();
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
}

// NOLINTEND(readability-function-cognitive-complexity)
