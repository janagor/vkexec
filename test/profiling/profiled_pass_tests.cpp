#include "recording_steps.hpp"
#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/config.hpp>
#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>
#include <vkexec_profiling/profile_event.hpp>
#include <vkexec_profiling/profiled.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <future>
#if VKEXEC_HAS_EXCEPTIONS
#include <exception>
#include <stdexcept>
#endif
#include <type_traits>
#include <utility>

namespace {
struct nonassignable_step
{
  nonassignable_step() = default;
  nonassignable_step(nonassignable_step const &) = delete;
  auto operator=(nonassignable_step const &) -> nonassignable_step & = delete;
  nonassignable_step(nonassignable_step &&) = default;
  auto operator=(nonassignable_step &&) -> nonassignable_step & = delete;
  ~nonassignable_step() = default;
  static auto record(vkexec::queue_context & /*ctx*/, VkCommandBuffer /*cmd*/) -> vkexec::status { return {}; }
};

struct unrelated_publish_step
{
  bool *called_{ nullptr };
  static auto record(vkexec::queue_context & /*ctx*/, VkCommandBuffer /*cmd*/) -> vkexec::status { return {}; }
  auto publish_after_gpu() const -> void { *called_ = true; }
};

struct completion_receiver
{
  using receiver_concept = stdexec::receiver_t;
  struct env
  {
  };
  std::promise<void> *done_{ nullptr };

  auto set_value() const && noexcept -> void { done_->set_value(); }
  auto set_error(vkexec::error const & /*error*/) const && noexcept -> void { done_->set_value(); }
#if VKEXEC_HAS_EXCEPTIONS
  auto set_error(std::exception_ptr /*exception*/) const && noexcept -> void { done_->set_value(); }
#endif
  auto set_stopped() const && noexcept -> void { done_->set_value(); }
  [[nodiscard]] static auto get_env() noexcept -> env { return {}; }
};

static_assert(vkexec::detail::static_pass_step<nonassignable_step>);
static_assert(std::move_constructible<vkexec::profiling::detail::profiled_pass_step<nonassignable_step>>);
static_assert(!std::is_move_assignable_v<vkexec::profiling::detail::profiled_pass_step<nonassignable_step>>);

}// namespace

TEST_CASE("unprofiled steps do not opt into profiling publication", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  bool called = false;
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::test::recording_step(unrelated_publish_step{ .called_ = &called });
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  REQUIRE_FALSE(called);
}


TEST_CASE("profiled primitive passes publish after static graph completion", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }

  auto pass = []() -> auto { return vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}); };
  auto graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "first", pass())
               | vkexec::profiling::profiled(*profiler, "second", pass());
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  auto events = profiler->take_completed();
  constexpr std::size_t region_count = 2;
  REQUIRE(events.size() == region_count);
  REQUIRE(events.at(0).name_ == "first");
  REQUIRE(events.at(1).name_ == "second");
  REQUIRE(events.at(0).submission_id_ == events.at(1).submission_id_);
  REQUIRE(events.at(0).status_ == vkexec::profiling::sample_status::valid);
  REQUIRE(events.at(1).status_ == vkexec::profiling::sample_status::valid);
}


TEST_CASE("profiled graph rejects a profiler from another device", "[vkexec][profiling][gpu]")
{
  auto profiler_context = vkexec::test::require_context();
  auto graph_context = vkexec::test::require_context();
  REQUIRE(profiler_context->device() != graph_context->device());
  auto profiler = vkexec::profiling::profiler::create(profiler_context.physical_device(), profiler_context->device());
  REQUIRE(profiler);
  int recorded = 0;
  auto graph =
    stdexec::schedule(graph_context->get_scheduler())
    | vkexec::profiling::profiled(
      *profiler, "foreign-device", vkexec::record([&recorded](VkCommandBuffer /*cmd*/) -> void { ++recorded; }));
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(outcome.failed());
  REQUIRE(outcome.error_.has_value());
  REQUIRE(outcome.error_.value().code_ == vkexec::make_error_code(vkexec::errc::invalid_argument));
  REQUIRE(recorded == 0);
  REQUIRE(profiler->take_completed().empty());
}


TEST_CASE("copying a profiled graph gives each execution its own queries", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::profiling::profiled(*profiler, "copy", vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}));
  static_assert(std::copy_constructible<decltype(graph)>);
  auto second = graph;
  auto first_result = vkexec::test::sync_wait_sender(std::move(graph));
  auto second_result = vkexec::test::sync_wait_sender(std::move(second));
  REQUIRE(vkexec::test::sync_wait_completed(first_result));
  REQUIRE(vkexec::test::sync_wait_completed(second_result));
  auto events = profiler->take_completed();
  constexpr std::size_t execution_count = 2;
  REQUIRE(events.size() == execution_count);
  REQUIRE(events.at(0).submission_id_ != events.at(1).submission_id_);
}

TEST_CASE("two profiled graph operations complete independently", "[vkexec][profiling][gpu]")
{
  constexpr std::uint32_t queries_per_pool = 4;
  constexpr std::uint32_t max_in_flight_regions = 2;
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(),
    ctx->device(),
    { .queries_per_pool_ = queries_per_pool, .max_in_flight_regions_ = max_in_flight_regions });
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto pass = []() -> auto { return vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}); };
  auto first = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "first", pass());
  auto second = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "second", pass());
  std::promise<void> first_done;
  std::promise<void> second_done;
  auto first_finished = first_done.get_future();
  auto second_finished = second_done.get_future();
  auto first_operation = stdexec::connect(std::move(first), completion_receiver{ .done_ = &first_done });
  auto second_operation = stdexec::connect(std::move(second), completion_receiver{ .done_ = &second_done });
  stdexec::start(first_operation);
  stdexec::start(second_operation);
  constexpr auto completion_timeout = std::chrono::seconds{ 5 };
  auto const first_status = first_finished.wait_for(completion_timeout);
  auto const second_status = second_finished.wait_for(completion_timeout);
  REQUIRE(first_status == std::future_status::ready);
  REQUIRE(second_status == std::future_status::ready);
  auto events = profiler->take_completed();
  constexpr std::size_t execution_count = 2;
  REQUIRE(events.size() == execution_count);
  REQUIRE(events.at(0).submission_id_ != events.at(1).submission_id_);
  REQUIRE(events.at(0).status_ == vkexec::profiling::sample_status::valid);
  REQUIRE(events.at(1).status_ == vkexec::profiling::sample_status::valid);
}

TEST_CASE("query capacity errors release unsubmitted graph allocations", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler =
    vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device(), { .max_in_flight_regions_ = 1 });
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto pass = []() -> auto { return vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}); };
  auto failed_graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "first", pass())
                      | vkexec::profiling::profiled(*profiler, "second", pass());
  auto failed = vkexec::test::sync_wait_sender(std::move(failed_graph));
  REQUIRE(failed.failed());
  REQUIRE(profiler->take_completed().empty());

  auto retry = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "retry", pass());
  auto completed = vkexec::test::sync_wait_sender(std::move(retry));
  REQUIRE(vkexec::test::sync_wait_completed(completed));
  REQUIRE(profiler->take_completed().size() == 1);
}

TEST_CASE("recording failure releases a profiled query pair", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler =
    vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device(), { .max_in_flight_regions_ = 1 });
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto failing = vkexec::test::make_callback_pass_step([](vkexec::queue_context &, VkCommandBuffer) -> vkexec::status {
    return vkexec::fail(vkexec::errc::invalid_argument, "injected recording failure");
  });
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::profiling::profiled(*profiler, "failed", vkexec::test::recording_step(failing));
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(outcome.failed());
  REQUIRE(profiler->take_completed().empty());

  auto retry =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::profiling::profiled(*profiler, "retry", vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}));
  auto completed = vkexec::test::sync_wait_sender(std::move(retry));
  REQUIRE(vkexec::test::sync_wait_completed(completed));
  REQUIRE(profiler->take_completed().size() == 1);
}

TEST_CASE("original after-GPU callback runs before publishing", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  bool callback_ran = false;
  auto step =
    vkexec::test::make_callback_pass_step([](vkexec::queue_context &, VkCommandBuffer) -> vkexec::status { return {}; },
      [&callback_ran]() -> void { callback_ran = true; });
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::profiling::profiled(*profiler, "callback", vkexec::test::recording_step(step));
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  REQUIRE(callback_ran);
  REQUIRE(profiler->take_completed().size() == 1);
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("later after-GPU callback failure suppresses completed samples", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto record = [](vkexec::queue_context &, VkCommandBuffer) -> vkexec::status { return {}; };
  auto first = vkexec::test::make_callback_pass_step(record, []() -> void {});
  auto second =
    vkexec::test::make_callback_pass_step(record, []() -> void { throw std::runtime_error("after_gpu failed"); });
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::profiling::profiled(*profiler, "first", vkexec::test::recording_step(first))
               | vkexec::profiling::profiled(*profiler, "second", vkexec::test::recording_step(second));
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(outcome.failed());
  REQUIRE(profiler->take_completed().empty());
}
#endif


TEST_CASE("external graph profiling publishes only after explicit completion", "[vkexec][profiling][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  auto pass = []() -> auto {
    return vkexec::record([](VkCommandBuffer command_buffer) -> void { (void)command_buffer; });
  };
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::profiling::profiled(*profiler, "external first", pass())
               | vkexec::profiling::profiled(*profiler, "external second", pass());
  auto recorded =
    vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE(recorded);
  CHECK(profiler->take_completed().empty());
  REQUIRE(scope.end_recording());
  REQUIRE(vkexec::detail::context_access::submit_and_wait(*ctx, scope.cmd_));
  CHECK(profiler->take_completed().empty());
  REQUIRE(recorded->mark_submitted());
  REQUIRE(recorded->complete());
  auto events = profiler->take_completed();
  REQUIRE(events.size() == 2);
  CHECK(events.at(0).submission_id_ == events.at(1).submission_id_);
  CHECK(events.at(0).region_index_ != events.at(1).region_index_);
}
