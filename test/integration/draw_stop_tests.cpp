// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "draw_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/config.hpp"
#include "vkexec/context.hpp"
#include "vkexec/error.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/queue_submit.hpp"
#include "vkexec/result.hpp"
#include "vkexec_graphics/draw_basic.hpp"
#include "vkexec_graphics/graphics_pipeline_resources.hpp"
#include "vkexec_graphics/present.hpp"
#include "vkexec_graphics/presenter.hpp"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <future>
#include <memory>
#include <stdexcept>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <thread>
#include <utility>
#include <vulkan/vulkan_core.h>

namespace vkexec::test::draw {

TEST_CASE("draw completes with set_stopped when stop is already requested", "[vkexec][draw][gpu]")
{
  // NOLINTNEXTLINE(misc-const-correctness) — draw() needs a mutable presenter reference
  presentation_fixture fixture;
  stdexec::inplace_stop_source source;
  source.request_stop();

  auto env_sender =
    stdexec::write_env(fixture.draw_sender(), stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto const waited = vkexec::test::sync_wait_sender(std::move(env_sender));
  REQUIRE(vkexec::test::sync_wait_stopped(waited));
}

TEST_CASE("draw observes pre-requested stop", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  stdexec::inplace_stop_source source;
  source.request_stop();

  auto sender = stdexec::schedule(fixture.win_.ctx().get_scheduler())
                | vkexec::draw(fixture.win_, fixture.pipeline_, triangle_vertices);
  auto stopped_sender = stdexec::write_env(sender, stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  auto const stopped = vkexec::test::sync_wait_sender(std::move(stopped_sender));
  REQUIRE(vkexec::test::sync_wait_stopped(stopped));

  auto retry = stdexec::schedule(fixture.win_.ctx().get_scheduler())
               | vkexec::draw(fixture.win_, fixture.pipeline_, triangle_vertices);
  auto const retried = vkexec::test::sync_wait_sender(retry);
  REQUIRE(vkexec::test::sync_wait_completed(retried));
}

TEST_CASE("draw reclaims frame slot when stop races with GPU completion", "[vkexec][draw][gpu]")
{
  // NOLINTNEXTLINE(misc-const-correctness) — draw() needs a mutable presenter reference
  presentation_fixture fixture;
  stdexec::inplace_stop_source source;

  auto env_sender =
    stdexec::write_env(fixture.draw_sender(), stdexec::prop{ stdexec::get_stop_token, source.get_token() });

  // Concurrent stop: ensure the presenter can still acquire frames after a raced cancel.
  std::thread stopper{ [&source]() -> void { source.request_stop(); } };

  (void)vkexec::test::sync_wait_sender(std::move(env_sender));
  stopper.join();

  for (int frame = 0; frame < post_stop_frames; ++frame) {
    auto const retry = vkexec::test::sync_wait_sender(fixture.draw_sender());
    REQUIRE(vkexec::test::sync_wait_completed(retry));
  }
}

TEST_CASE("draw presents multiple frames without leaking frame slots", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;

  for (int frame = 0; frame < frame_slots + post_stop_frames; ++frame) {
    auto const waited = vkexec::test::sync_wait_sender(fixture.draw_sender());
    REQUIRE(vkexec::test::sync_wait_completed(waited));
  }

  fixture.win_.wait_idle();
}

TEST_CASE("default draw composes with then let_value and sync_wait", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  int continuations{};
  auto work = fixture.draw_sender() | stdexec::then([&]() noexcept -> void { ++continuations; })
              | stdexec::let_value([&]() noexcept -> auto {
                  ++continuations;
                  return stdexec::just();
                });
  REQUIRE(continuations == 0);
  auto const completed = stdexec::sync_wait(std::move(work));
  REQUIRE(completed.has_value());
  REQUIRE(continuations == 2);
}

TEST_CASE("generic draw predecessor composes with then let_value and standard sync_wait", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  int continuations{};
  auto work = stdexec::just() | stdexec::continues_on(fixture.win_.ctx().get_scheduler())
              | vkexec::draw(fixture.win_, fixture.pipeline_, triangle_vertices)
              | stdexec::then([&]() noexcept -> void { ++continuations; }) | stdexec::let_value([&]() noexcept -> auto {
                  ++continuations;
                  return stdexec::just();
                });
  REQUIRE(continuations == 0);
  auto const completed = stdexec::sync_wait(std::move(work));
  REQUIRE(completed.has_value());
  REQUIRE(continuations == 2);
}

TEST_CASE("default draw succeeds without drawing while presenter is suspended", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  REQUIRE(fixture.win_.resize(0, 0));
  auto const completed = stdexec::sync_wait(fixture.draw_sender());
  REQUIRE(completed.has_value());
  REQUIRE(fixture.win_.needs_resize());
}

TEST_CASE("presenter suspends at zero extent and resumes after resize", "[vkexec][draw][gpu]")
{
  auto win = make_window_presenter();

  REQUIRE(win.resize(0, 0));
  REQUIRE(win.needs_resize());
  auto suspended = win.begin_frame();
  REQUIRE(suspended.has_value());
  REQUIRE_FALSE(suspended->has_value());

  REQUIRE(win.resize(presenter_width, presenter_height));
  REQUIRE_FALSE(win.needs_resize());
  auto resumed = win.begin_frame();
  REQUIRE(resumed.has_value());
  if (!resumed->has_value()) { FAIL("presenter remained suspended after non-zero resize"); }
  vkexec::frame const resumed_frame = **resumed;
  REQUIRE(win.end_frame(resumed_frame));
  win.wait_idle();
}

TEST_CASE("borrowable graphics resources draw without owning pipeline", "[vkexec][draw][gpu][execution]")
{
  auto win = make_window_presenter();
  auto resources_result = vkexec::create(win.ctx(),
    win.render_pass(),
    vkexec::graphics_pipeline_config{},
    vkexec::shaders::triangle_vert,
    vkexec::shaders::triangle_frag);
  REQUIRE(resources_result.has_value());
  auto resources = vkexec::expected_take(resources_result);

  auto const waited = vkexec::test::sync_wait_sender(
    stdexec::schedule(win.ctx().get_scheduler()) | vkexec::draw(win, resources, VK_NULL_HANDLE, triangle_vertices));
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  win.wait_idle();
  vkexec::destroy(win.ctx(), resources);
}

TEST_CASE("graphics pass helpers leave command-buffer recording open", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto begun = fixture.win_.begin_frame();
  REQUIRE(begun.has_value());
  REQUIRE(begun->has_value());
  vkexec::frame const frame = begun->value_or(vkexec::frame{});

  auto allocated = fixture.win_.ctx().allocate_command_buffer(fixture.win_.ctx().graphics_queue_ref());
  REQUIRE(allocated.has_value());
  VkCommandBuffer cmd = vkexec::expected_take(allocated);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

  REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
  vkexec::record_draw_pass(cmd,
    fixture.win_.render_pass(),
    frame.framebuffer_,
    frame.extent_,
    fixture.pipeline_.config(),
    fixture.pipeline_.bind(),
    triangle_vertices);
  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  REQUIRE(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
  REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
  fixture.pipeline_.record_pass(cmd, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);
  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  fixture.win_.ctx().free_command_buffer(cmd);
  REQUIRE(fixture.win_.end_frame(frame));
  fixture.win_.wait_idle();
}

TEST_CASE("presenter finishes once before external submission", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto begun = fixture.win_.begin_frame();
  REQUIRE(begun.has_value());
  REQUIRE(begun->has_value());
  vkexec::frame const frame = begun->value_or(vkexec::frame{});
  fixture.pipeline_.record_pass(
    frame.command_buffer_, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);

  REQUIRE(fixture.win_.finish_frame_recording(frame));
  REQUIRE_FALSE(fixture.win_.finish_frame_recording(frame));
  auto sync = fixture.win_.submission_sync(frame);
  REQUIRE(sync.has_value());

  std::array<VkCommandBuffer, 1> const commands{ frame.command_buffer_ };
  std::array<vkexec::semaphore_submit, 1> const waits{ sync->image_available_wait_ };
  std::array<vkexec::semaphore_submit, 1> const signals{ sync->render_finished_signal_ };
  REQUIRE(fixture.win_.ctx().submit(vkexec::queue_submit{
    .command_buffers_ = commands,
    .waits_ = waits,
    .signals_ = signals,
    .fence_ = sync->fence_,
    .queue_ = fixture.win_.ctx().graphics_queue(),
  }));
  REQUIRE(fixture.win_.present_submitted(frame));
  fixture.win_.wait_idle();
}

TEST_CASE("presenter end_frame accepts an explicitly finished frame", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto begun = fixture.win_.begin_frame();
  REQUIRE(begun.has_value());
  REQUIRE(begun->has_value());
  vkexec::frame const frame = begun->value_or(vkexec::frame{});
  fixture.pipeline_.record_pass(
    frame.command_buffer_, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);

  REQUIRE(fixture.win_.finish_frame_recording(frame));
  REQUIRE(fixture.win_.end_frame(frame));
  fixture.win_.wait_idle();
}

TEST_CASE("presenter rejects presenting a recording frame", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto begun = fixture.win_.begin_frame();
  REQUIRE(begun.has_value());
  REQUIRE(begun->has_value());
  vkexec::frame const frame = begun->value_or(vkexec::frame{});
  fixture.pipeline_.record_pass(
    frame.command_buffer_, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);

  REQUIRE_FALSE(fixture.win_.present_submitted(frame));
  REQUIRE(fixture.win_.end_frame(frame));
  fixture.win_.wait_idle();
}

TEST_CASE("cancelled presentation graph releases its acquired frame", "[vkexec][draw][gpu]")
{
  auto win = make_window_presenter();
  stdexec::inplace_stop_source source;
  source.request_stop();
  for (int index{}; index < repeated_aborts; ++index) {
    auto acquired = win.acquire_frame();
    REQUIRE(acquired.has_value());
    REQUIRE(acquired->has_value());
    vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});
    auto graph = stdexec::schedule(win.ctx().get_scheduler()) | vkexec::on_queue(win.ctx().graphics_queue_ref())
                 | vkexec::custom_pass([](VkCommandBuffer /*cmd*/) -> void {}) | vkexec::present(win, frame);
    auto stopped = stdexec::write_env(std::move(graph), stdexec::prop{ stdexec::get_stop_token, source.get_token() });
    auto const outcome = vkexec::test::sync_wait_sender(std::move(stopped));
    REQUIRE(vkexec::test::sync_wait_stopped(outcome));
  }

  auto retry = win.acquire_frame();
  REQUIRE(retry.has_value());
  REQUIRE(retry->has_value());
  vkexec::acquired_frame const retry_frame = retry->value_or(vkexec::acquired_frame{});
  REQUIRE(win.abandon_frame(retry_frame));
}

TEST_CASE("invalid presentation graph releases its acquired frame", "[vkexec][draw][gpu]")
{
  auto win = make_window_presenter();
  auto acquired = win.acquire_frame();
  REQUIRE(acquired.has_value());
  REQUIRE(acquired->has_value());
  vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});

  auto graph = stdexec::schedule(win.ctx().get_scheduler()) | vkexec::on_queue(vkexec::queue_ref{})
               | vkexec::custom_pass([](VkCommandBuffer /*cmd*/) -> void {}) | vkexec::present(win, frame);
  auto const outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(outcome.failed());

  auto retry = win.acquire_frame();
  REQUIRE(retry.has_value());
  REQUIRE(retry->has_value());
  vkexec::acquired_frame const retry_frame = retry->value_or(vkexec::acquired_frame{});
  REQUIRE(win.abandon_frame(retry_frame));
}

TEST_CASE("recording failure releases an acquired presentation frame", "[vkexec][draw][gpu]")
{
  auto win = make_window_presenter();
  auto acquired = win.acquire_frame();
  REQUIRE(acquired.has_value());
  REQUIRE(acquired->has_value());
  vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});

  auto graph = stdexec::schedule(win.ctx().get_scheduler()) | vkexec::on_queue(win.ctx().graphics_queue_ref())
               | vkexec::custom_pass([](VkCommandBuffer /*cmd*/) -> vkexec::status {
                   return vkexec::fail(vkexec::errc::invalid_argument, "intentional recording failure");
                 })
               | vkexec::present(win, frame);
  auto const outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(outcome.failed());

  auto retry = win.acquire_frame();
  REQUIRE(retry.has_value());
  REQUIRE(retry->has_value());
  vkexec::acquired_frame const retry_frame = retry->value_or(vkexec::acquired_frame{});
  REQUIRE(win.abandon_frame(retry_frame));
}

TEST_CASE("abandoning a frame restores a reset presentation fence", "[vkexec][draw][gpu]")
{
  auto win = make_window_presenter();
  auto acquired = win.acquire_frame();
  REQUIRE(acquired.has_value());
  REQUIRE(acquired->has_value());
  vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});
  auto sync = win.submission_sync(frame);
  REQUIRE(sync.has_value());
  VkFence fence = sync->fence_;
  REQUIRE(vkResetFences(win.ctx().device(), single_subresource, &fence) == VK_SUCCESS);
  REQUIRE(win.abandon_frame(frame));

  auto retry = win.acquire_frame();
  REQUIRE(retry.has_value());
  REQUIRE(retry->has_value());
  vkexec::acquired_frame const retry_frame = retry->value_or(vkexec::acquired_frame{});
  REQUIRE(win.abandon_frame(retry_frame));
}

TEST_CASE("presentation graph submits and presents an acquired frame", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto acquired = fixture.win_.acquire_frame();
  REQUIRE(acquired.has_value());
  REQUIRE(acquired->has_value());
  vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});
  auto sync = fixture.win_.submission_sync(frame);
  REQUIRE(sync.has_value());
  VkFence fence = sync->fence_;

  bool retired_before_followup{};
  auto graph = stdexec::schedule(fixture.win_.ctx().get_scheduler())
               | vkexec::on_queue(fixture.win_.ctx().graphics_queue_ref())
               | vkexec::record([&](VkCommandBuffer cmd) -> void {
                   fixture.pipeline_.record_pass(
                     cmd, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);
                 })
               | vkexec::present(fixture.win_, frame) | vkexec::record([&](VkCommandBuffer /*cmd*/) -> void {
                   retired_before_followup = !fixture.win_.submission_sync(frame)
                                             && vkGetFenceStatus(fixture.win_.ctx().device(), fence) == VK_SUCCESS;
                 });
  auto const outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  CHECK(retired_before_followup);
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), fence) == VK_SUCCESS);

  auto retry = fixture.win_.acquire_frame();
  REQUIRE(retry.has_value());
  REQUIRE(retry->has_value());
  vkexec::acquired_frame const retry_frame = retry->value_or(vkexec::acquired_frame{});
  REQUIRE(fixture.win_.abandon_frame(retry_frame));
}


TEST_CASE("draw_layers presents with presenter-owned recording", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  auto const waited = vkexec::test::sync_wait_sender(
    stdexec::schedule(fixture.win_.ctx().get_scheduler())
    | vkexec::draw_layers(fixture.win_, { { .pipeline_ = &fixture.pipeline_, .vertex_count_ = triangle_vertices } }));
  REQUIRE(vkexec::test::sync_wait_completed(waited));
  fixture.win_.wait_idle();
}

// NOLINTEND(readability-function-cognitive-complexity)

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("recording exception recovers the same presenter", "[vkexec][draw][gpu][failure]")
{
  presentation_fixture fixture;
  std::promise<bool> done;
  auto future = done.get_future();
  draw_error_receiver receiver{ &done };
  vkexec::detail::draw_backend backend{ .ctx_ = &fixture.win_.ctx(), .win_ = &fixture.win_, .registration_ = {} };
  // Keep the receiver and presenter alive even if the deadline assertion fails.
  draw_completion_guard const drain{ future };
  vkexec::detail::start_draw_async_impl(
    true,
    backend,
    [&](vkexec::frame &drawn) -> void {
      fixture.pipeline_.record_pass(
        drawn.command_buffer_, fixture.win_.render_pass(), drawn.framebuffer_, drawn.extent_, triangle_vertices);
      throw std::runtime_error("injected recording failure");
    },
    receiver);
  // The cleanup frame uses asynchronous retirement before reporting the error.
  REQUIRE(future.wait_for(draw_timeout) == std::future_status::ready);
  REQUIRE(future.get());
  REQUIRE_FALSE(fixture.win_.needs_resize());
  auto retry = vkexec::test::sync_wait_sender(fixture.draw_sender());
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}
#endif

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
TEST_CASE("failed draw restores or invalidates its presenter before completion", "[vkexec][draw][gpu][failure]")
{
  presentation_fixture fixture;
  bool recreation_required{};
  fail_draw_finish = false;
  fail_draw_submit = false;
  fail_draw_present = false;
  SECTION("finish recording fails") { fail_draw_finish = true; }
  SECTION("submission fails") { fail_draw_submit = true; }
  SECTION("presentation fails") { fail_draw_present = recreation_required = true; }
  SECTION("recovery submission also fails")
  {
    fail_draw_finish = true;
    fail_draw_submit = true;
    recreation_required = true;
  }
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = draw_submit_fault;
  dispatch.end_command_buffer_ = draw_finish_fault;
  dispatch.queue_present_ = draw_present_fault;
  {
    draw_dispatch_install installed{ dispatch, fixture.win_.ctx() };
    auto failed = vkexec::test::sync_wait_sender(fixture.draw_sender());
    REQUIRE(failed.failed());
    REQUIRE(fixture.win_.needs_resize() == recreation_required);
  }
  if (recreation_required) {
    // This also proves frame_open_ was released before error completion.
    REQUIRE(fixture.win_.resize(presenter_width, presenter_height));
    REQUIRE_FALSE(fixture.win_.needs_resize());
  }
  auto retry = vkexec::test::sync_wait_sender(fixture.draw_sender());
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}
#endif

TEST_CASE("draw terminal callback releases the final runtime owners safely", "[vkexec][draw][gpu][lifetime]")
{
  auto fixture = std::make_unique<presentation_fixture>();
  auto const host_thread = fixture->win_.ctx().host_agent_thread_id();
  auto retired = vkexec::detail::retirement_future(vkexec::detail::context_access::state(fixture->win_.ctx()));
  std::weak_ptr<vkexec::detail::context_state> const runtime =
    vkexec::detail::context_access::state(fixture->win_.ctx());
  auto probe = std::make_shared<draw_owner_release_state>();
  probe->starter_thread_ = std::this_thread::get_id();
  auto future = probe->completed_.get_future();
  using operation = decltype(stdexec::connect(
    std::declval<decltype(fixture->draw_sender())>(), std::declval<draw_owner_release_receiver>()));
  struct owned_operation
  {
    operation connected_;
    explicit owned_operation(decltype(fixture->draw_sender()) sender, draw_owner_release_receiver receiver)
      : connected_(stdexec::connect(std::move(sender), std::move(receiver)))
    {}
  };
  auto connected = std::make_unique<owned_operation>(fixture->draw_sender(), draw_owner_release_receiver{ probe });
  probe->release_owners_ = [&]() noexcept -> void {
    connected.reset();
    fixture.reset();
  };
  draw_completion_guard const drain{ future };
  stdexec::start(connected->connected_);
  REQUIRE(probe->entered_.try_acquire_for(draw_timeout));
  // start() has now returned. The only runtime owners are in connected/fixture; the
  // promise, weak_ptr, retirement future and probe do not retain the context.
  probe->release_.release();
  REQUIRE(future.wait_for(draw_timeout) == std::future_status::ready);
  REQUIRE(future.get());
  REQUIRE(!connected);
  REQUIRE(!fixture);
  if (retired.wait_for(draw_timeout) != std::future_status::ready) { fail_draw_test_timeout("runtime retirement"); }
  // Expiration alone is insufficient: this future is satisfied after actual
  // worker joins and device destruction by the separate retirement executor.
  retired.get();
  REQUIRE(runtime.expired());
  // A usable fixture must exercise an actual submission, not inline no-frame success.
  REQUIRE(probe->completion_thread_ != probe->starter_thread_);
  REQUIRE(probe->completion_thread_ != host_thread);
}

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
TEST_CASE("generic draw submits once and delays continuations until GPU retirement", "[vkexec][draw][gpu]")
{
  presentation_fixture fixture;
  draw_slot_delay delay;
  draw_slot_delay_scope delay_scope{ delay };
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = draw_slot_submit;
  dispatch.wait_for_fences_ = draw_slot_wait;
  draw_dispatch_install installed{ dispatch, fixture.win_.ctx() };

  std::atomic<int> predecessors{};
  std::atomic<int> continuations{};
  std::atomic<bool> retired_before_continuation{};
  auto outcome = std::make_shared<draw_slot_outcome>();
  auto completed = outcome->completed_.get_future();
  auto work =
    stdexec::just() | stdexec::then([&]() noexcept -> void { ++predecessors; })
    | stdexec::continues_on(fixture.win_.ctx().get_scheduler())
    | vkexec::draw(fixture.win_, fixture.pipeline_, triangle_vertices) | stdexec::then([&]() noexcept -> void {
        retired_before_continuation = vkGetFenceStatus(fixture.win_.ctx().device(), delay.first_.load()) == VK_SUCCESS;
        ++continuations;
      })
    | stdexec::let_value([&]() noexcept {
        ++continuations;
        return stdexec::just();
      });
  auto operation = stdexec::connect(std::move(work), draw_slot_receiver{ outcome });
  draw_completion_guard const drain{ completed };
  REQUIRE(predecessors.load() == 0);
  REQUIRE(continuations.load() == 0);
  REQUIRE(outcome->terminals_.load() == 0);
  stdexec::start(operation);

  REQUIRE(delay.entered_.try_acquire_for(draw_timeout));
  auto const submissions = delay.wait_for_submissions(1);
  REQUIRE(submissions.has_value());
  REQUIRE(submissions->count_ == 1);
  REQUIRE(predecessors.load() == 1);
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), submissions->fences_[0]) == VK_SUCCESS);
  REQUIRE(continuations.load() == 0);
  REQUIRE(outcome->terminals_.load() == 0);

  delay.release_.release();
  REQUIRE(completed.wait_for(draw_timeout) == std::future_status::ready);
  REQUIRE(completed.get());
  REQUIRE(retired_before_continuation.load());
  REQUIRE(continuations.load() == 2);
  REQUIRE(outcome->terminals_.load() == 1);
  REQUIRE(outcome->values_.load() == 1);
  auto const final_submissions = delay.wait_for_submissions(1);
  REQUIRE(final_submissions.has_value());
  REQUIRE(final_submissions->count_ == 1);
}

TEST_CASE("draw slot reuse preserves fences while completion is delayed", "[vkexec][draw][gpu][failure]")
{
  presentation_fixture fixture;
  draw_slot_delay delay;
  draw_slot_delay_scope delay_scope{ delay };
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = draw_slot_submit;
  dispatch.wait_for_fences_ = draw_slot_wait;
  draw_dispatch_install installed{ dispatch, fixture.win_.ctx() };
  std::array<std::shared_ptr<draw_slot_outcome>, 4> outcomes;
  std::array<std::future<bool>, 4> completed;
  for (std::size_t index{}; index < outcomes.size(); ++index) {
    outcomes[index] = std::make_shared<draw_slot_outcome>();
    completed[index] = outcomes[index]->completed_.get_future();
  }
  // D starts on the worker from A's completion, while B's registration is still
  // pending. Reuse must not wait for the same worker to deliver B's completion.
  vkexec::draw_sender const direct_draw{ .state_ = vkexec::detail::context_access::state(fixture.win_.ctx()),
    .win_ = &fixture.win_,
    .pipeline_ = &fixture.pipeline_,
    .vertex_count_ = triangle_vertices };
  auto d = stdexec::connect(direct_draw, draw_slot_receiver{ outcomes[3] });
  auto a = stdexec::connect(direct_draw, draw_slot_receiver{ outcomes[0], [&]() noexcept { stdexec::start(d); } });
  auto b = stdexec::connect(direct_draw, draw_slot_receiver{ outcomes[1] });
  auto c = stdexec::connect(direct_draw, draw_slot_receiver{ outcomes[2] });
  draw_completion_guard guard_a{ completed[0] };
  draw_completion_guard guard_b{ completed[1] };
  draw_completion_guard guard_c{ completed[2] };
  draw_completion_guard guard_d{ completed[3] };
  stdexec::start(a);
  REQUIRE(delay.entered_.try_acquire_for(draw_timeout));
  auto const first_fence = delay.first_.load();
  REQUIRE(first_fence != VK_NULL_HANDLE);
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), first_fence) == VK_SUCCESS);
  REQUIRE(outcomes[0]->terminals_.load() == 0);
  stdexec::start(b);
  stdexec::start(c);
  auto const three_submissions = delay.wait_for_submissions(3);
  REQUIRE(three_submissions.has_value());
  REQUIRE(three_submissions->count_ == 3);
  REQUIRE(three_submissions->fences_[2] != first_fence);
  // A still owns its signaled generation even after the first slot was reused.
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), first_fence) == VK_SUCCESS);
  REQUIRE(outcomes[0]->terminals_.load() == 0);
  delay.release_.release();
  for (std::size_t index{}; index < completed.size(); ++index) {
    REQUIRE(completed[index].wait_for(draw_timeout) == std::future_status::ready);
    REQUIRE(completed[index].get());
    REQUIRE(outcomes[index]->terminals_.load() == 1);
    REQUIRE(outcomes[index]->values_.load() == 1);
  }
  auto const four_submissions = delay.wait_for_submissions(4);
  REQUIRE(four_submissions.has_value());
  REQUIRE(four_submissions->count_ == 4);
  REQUIRE(four_submissions->fences_[3] != four_submissions->fences_[1]);
}

TEST_CASE("present slot reuse preserves fences while completion is delayed", "[vkexec][present][gpu][failure]")
{
  presentation_fixture fixture;
  draw_slot_delay delay;
  draw_slot_delay_scope delay_scope{ delay };
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = draw_slot_submit;
  dispatch.wait_for_fences_ = draw_slot_wait;
  draw_dispatch_install installed{ dispatch, fixture.win_.ctx() };

  std::array<std::shared_ptr<draw_slot_outcome>, 3> outcomes;
  std::array<std::future<bool>, 3> completed;
  for (std::size_t index{}; index < outcomes.size(); ++index) {
    outcomes[index] = std::make_shared<draw_slot_outcome>();
    completed[index] = outcomes[index]->completed_.get_future();
  }
  auto connect_present = [&](std::shared_ptr<draw_slot_outcome> const &outcome) {
    auto acquired = fixture.win_.acquire_frame();
    REQUIRE(acquired.has_value());
    REQUIRE(acquired->has_value());
    vkexec::acquired_frame const frame = acquired->value_or(vkexec::acquired_frame{});
    // The presenter's render pass leaves the swapchain image in PRESENT_SRC_KHR.
    return stdexec::connect(
      stdexec::schedule(fixture.win_.ctx().get_scheduler()) | vkexec::on_queue(fixture.win_.ctx().graphics_queue_ref())
        | vkexec::custom_pass([&, frame](VkCommandBuffer cmd) {
            fixture.pipeline_.record_pass(
              cmd, fixture.win_.render_pass(), frame.framebuffer_, frame.extent_, triangle_vertices);
          })
        | vkexec::present(fixture.win_, frame),
      draw_slot_receiver{ outcome });
  };

  // Acquire is serialized by the presenter; connect/start each frame only after the
  // previous present_submitted advanced the slot. The delayed worker still owns A.
  auto a = connect_present(outcomes[0]);
  draw_completion_guard guard_a{ completed[0] };
  stdexec::start(a);
  REQUIRE(delay.entered_.try_acquire_for(draw_timeout));
  auto const first_fence = delay.first_.load();
  REQUIRE(first_fence != VK_NULL_HANDLE);
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), first_fence) == VK_SUCCESS);
  REQUIRE(outcomes[0]->terminals_.load() == 0);
  auto b = connect_present(outcomes[1]);
  draw_completion_guard guard_b{ completed[1] };
  stdexec::start(b);
  auto c = connect_present(outcomes[2]);
  draw_completion_guard guard_c{ completed[2] };
  stdexec::start(c);
  auto const three_submissions = delay.wait_for_submissions(3);
  REQUIRE(three_submissions.has_value());
  REQUIRE(three_submissions->count_ == 3);
  REQUIRE(three_submissions->fences_[2] != first_fence);
  REQUIRE(vkGetFenceStatus(fixture.win_.ctx().device(), first_fence) == VK_SUCCESS);
  REQUIRE(outcomes[0]->terminals_.load() == 0);
  delay.release_.release();
  for (std::size_t index{}; index < completed.size(); ++index) {
    REQUIRE(completed[index].wait_for(draw_timeout) == std::future_status::ready);
    REQUIRE(completed[index].get());
    REQUIRE(outcomes[index]->terminals_.load() == 1);
    REQUIRE(outcomes[index]->values_.load() == 1);
  }
}
#endif

}// namespace vkexec::test::draw
