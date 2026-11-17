#ifndef VKEXEC_GRAPHICS_DRAW_BASIC_HPP
#define VKEXEC_GRAPHICS_DRAW_BASIC_HPP

#include <vkexec/config.hpp>
#include <vkexec/detail/sender_expr.hpp>
#include <vkexec/detail/stop.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/mesh.hpp>
#include <vkexec_graphics/presenter.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace vkexec::detail {

struct draw_t
{
};

template<class Receiver>
auto complete_draw(Receiver &&receiver, std::optional<error> failure, bool stopped) noexcept -> void
{
  if (failure) {
    stdexec::set_error(std::forward<Receiver>(receiver), std::move(*failure));
  } else if (stopped) {
    stdexec::set_stopped(std::forward<Receiver>(receiver));
  } else {
    stdexec::set_value(std::forward<Receiver>(receiver));
  }
}

struct draw_recovery_state
{
  frame frame_{};
  bool acquired_{};
  bool invalidate_{};
};

template<class Backend, class Receiver>
auto finish_draw_failure(Backend &backend,
  Receiver &receiver,
  std::shared_ptr<draw_recovery_state> const &recovery,
  std::unique_ptr<prepared_fence_wait> const &wait,
  VkFence &submitted,
  error failure) noexcept -> void
{
  if (recovery && recovery->acquired_) {
    if (submitted != VK_NULL_HANDLE) {
      recovery->invalidate_ = true;
      wait->arm(submitted, std::move(failure));
      return;
    }
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      // Submit a clear recovery frame using the existing acquire semaphore.
      // It has its own retirement, but preserves the original execution error.
      auto aborted = backend.abort(recovery->frame_, submitted);
      if (submitted != VK_NULL_HANDLE) {
        recovery->invalidate_ = !aborted;
        wait->arm(submitted, std::move(failure));
        return;
      }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      if (submitted != VK_NULL_HANDLE) {
        recovery->invalidate_ = true;
        wait->arm(submitted, std::move(failure));
        return;
      }
    }
#endif
    // Cleanup could not submit. Hold the acquire/sync state until recreation;
    // subsequent begin_frame returns no frame rather than a stuck-open error.
    backend.invalidate(recovery->frame_);
  }
  stdexec::set_error(std::move(receiver), std::move(failure));
}

// Backend seam keeps lifecycle ordering and frame recovery testable without a device.
// submit/abort set submitted before anything that can fail after queue submission.
template<class Backend, class Record, class Receiver>
auto start_draw_async_impl(bool valid_context, Backend &backend, Record &&record, Receiver &receiver) noexcept -> void
{
  std::unique_ptr<prepared_fence_wait> wait;
  std::shared_ptr<draw_recovery_state> recovery;
  VkFence submitted{ VK_NULL_HANDLE };

#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    auto const token = receiver_stop_token(receiver);
    if (stop_requested(token)) {
      stdexec::set_stopped(std::move(receiver));
      return;
    }
    if (!valid_context) {
      stdexec::set_error(std::move(receiver), make_error(errc::invalid_argument, "draw requires a context"));
      return;
    }
    recovery = std::make_shared<draw_recovery_state>();
    auto registration = backend.prepare(token,
      [recovery, after_retire = backend.retirement_recovery(), &receiver](
        std::optional<error> failure, bool stopped) noexcept -> void {
        if (recovery->invalidate_) { after_retire(recovery->frame_); }
        complete_draw(std::move(receiver), std::move(failure), stopped);
      });
    if (!registration) {
      stdexec::set_error(std::move(receiver), std::move(registration.error()));
      return;
    }
    wait = std::move(*registration);
    if (!wait) {
      stdexec::set_error(
        std::move(receiver), make_error(errc::invalid_argument, "draw backend returned no registration"));
      return;
    }
    if (stop_requested(token)) {
      stdexec::set_stopped(std::move(receiver));
      return;
    }
    auto frame_result = backend.begin();
    if (!frame_result) {
      stdexec::set_error(std::move(receiver), std::move(frame_result.error()));
      return;
    }
    if (!frame_result->has_value()) {
      stdexec::set_value(std::move(receiver));
      return;
    }
    recovery->frame_ = **frame_result;
    recovery->acquired_ = true;
    std::forward<Record>(record)(recovery->frame_);
    auto outcome = backend.submit(recovery->frame_, submitted);
    if (!outcome) {
      finish_draw_failure(backend, receiver, recovery, wait, submitted, std::move(outcome.error()));
    } else if (submitted == VK_NULL_HANDLE) {
      finish_draw_failure(backend,
        receiver,
        recovery,
        wait,
        submitted,
        make_error(errc::invalid_argument, "draw backend succeeded without a submission fence"));
    } else {
      wait->arm(submitted);
    }
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    finish_draw_failure(backend, receiver, recovery, wait, submitted, unexpected_exception_error());
  }
#endif
}

struct draw_backend
{
  context *ctx_;
  owned::presenter *win_;
  std::shared_ptr<draw_fence_registration> registration_;

  template<class Token, class Done> auto prepare(Token token, Done done) -> result<std::unique_ptr<prepared_fence_wait>>
  {
    stop_fn stop;
    if constexpr (!stdexec::unstoppable_token<Token>) {
      stop = [token]() noexcept -> bool { return stop_requested(token); };
    }
    registration_ = std::make_shared<draw_fence_registration>(context_access::state(*ctx_));
    return ::vkexec::detail::context_access::prepare_borrowed_fence_wait(*ctx_,
      std::move(stop),
      [registration = registration_, done = std::move(done)](
        std::optional<error> failure, bool stopped) mutable noexcept -> void {
        // finish_job has removed the job and made its final fence observation.
        // Release before user code so nested draws may reset/reuse the slot.
        registration->released_.store(true, std::memory_order_release);
        done(std::move(failure), stopped);
      });
  }

  [[nodiscard]] auto begin() const -> result<std::optional<frame>>
  {
    auto begun = win_->begin_frame();
    if (begun && begun->has_value()) { win_->track_draw_completion(registration_); }
    return begun;
  }

  auto submit(frame const &drawn, VkFence &submitted) const -> status
  {
    VKEXEC_TRY(win_->finish_frame_recording(drawn));
    return submit_finished(drawn, submitted);
  }

  auto abort(frame const &drawn, VkFence &submitted) const -> status
  {
    VKEXEC_TRY(win_->prepare_draw_abort(drawn));
    return submit_finished(drawn, submitted);
  }

  auto invalidate(frame const &drawn) const noexcept -> void { win_->invalidate_draw_frame(drawn); }

  [[nodiscard]] auto retirement_recovery() const noexcept
  {
    // The local backend/facade is gone by completion. Capture only the borrowed
    // presenter, whose lifetime extends through the terminal callback.
    return [win = win_](frame const &drawn) noexcept -> void { win->invalidate_draw_frame(drawn); };
  }

  [[nodiscard]] auto submit_finished(frame const &drawn, VkFence &submitted) const -> status
  {
    VKEXEC_TRY_ASSIGN(sync, win_->submission_sync(drawn));
    if (sync.fence_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "draw requires a submission fence"); }
    std::array<VkCommandBuffer, 1> const commands{ drawn.command_buffer_ };
    std::array<semaphore_submit, 1> const waits{ sync.image_available_wait_ };
    std::array<semaphore_submit, 1> const signals{ sync.render_finished_signal_ };
    VKEXEC_TRY(ctx_->submit(queue_submit{ .command_buffers_ = commands,
      .waits_ = waits,
      .signals_ = signals,
      .fence_ = sync.fence_,
      .queue_ = ctx_->graphics_queue() }));
    submitted = sync.fence_;
    auto presented = win_->present_submitted(drawn);
    if (!presented) { return fail(std::move(presented.error())); }
    if (*presented == VK_NULL_HANDLE || *presented != submitted) {
      return fail(errc::invalid_argument, "presenter returned an invalid submission fence");
    }
    return {};
  }
};

template<class Record, class Receiver>
auto start_draw_async(context_handle const &state, owned::presenter *win, Record &&record, Receiver &receiver) noexcept
  -> void
{
  // Invalid contexts and pre-requested stop are handled before touching borrowed objects.
  if (receiver_stop_requested(receiver)) {
    stdexec::set_stopped(std::move(receiver));
    return;
  }
  if (!state || !win) {
    stdexec::set_error(std::move(receiver), error{ .code_ = make_error_code(errc::invalid_argument), .detail_ = {} });
    return;
  }
  auto facade = context_access::facade(state);
  draw_backend backend{ .ctx_ = &facade, .win_ = win, .registration_ = {} };
  start_draw_async_impl(true, backend, std::forward<Record>(record), receiver);
}

}// namespace vkexec::detail

namespace vkexec {

struct draw_data
{
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  std::uint32_t vertex_count_{ 0 };
};

using draw_closure = detail::expr_closure<detail::draw_t, draw_data>;

struct draw_mesh_data
{
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  mesh_draw const *drawn_{ nullptr };
};

using draw_mesh_closure = detail::expr_closure<detail::draw_t, draw_mesh_data>;

//! One layer in a multi-pipeline frame (`draw_layers`).
struct draw_layer
{
  owned::graphics_pipeline *pipeline_{ nullptr };
  std::uint32_t vertex_count_{ 0 };
};

struct draw_layers_data
{
  owned::presenter *win_{ nullptr };
  std::vector<draw_layer> layers_;
};

using draw_layers_closure = detail::expr_closure<detail::draw_t, draw_layers_data>;

/**
 * Builds a closure that presents one frame: acquire -> record draw -> submit -> present.
 *
 * Construction is lazy. start() acquires, records, submits and presents, then
 * completion is delivered by the fence agent after GPU retirement. This does not
 * guarantee that the image has appeared on the display. No completion scheduler
 * is advertised. If acquisition supplies no frame, completion is successful.
 *
 * A stop observed before acquisition submits no work. Once a frame is acquired,
 * cancellation is deferred until retirement; execution errors take precedence.
 * Borrowed presenter, pipelines, mesh and descriptor resources, and the connected
 * operation state must remain alive until the terminal callback.
 *
 * Pipe onto a sender completing on a vkexec scheduler, for example
 * `just() | continues_on(scheduler) | draw(win, pipe, 3)`.
 * Predecessor error and stop completions propagate without acquiring a frame.
 *
 * @param win Window owning the swapchain and frame sync.
 * @param pipeline Graphics pipeline compatible with `win.render_pass()`.
 * @param vertex_count Vertex count for a non-indexed draw.
 */
inline auto draw(owned::presenter &win, owned::graphics_pipeline &pipeline, std::uint32_t vertex_count) -> draw_closure
{
  return detail::make_expr_closure(
    detail::draw_t{}, draw_data{ .win_ = &win, .pipeline_ = &pipeline, .vertex_count_ = vertex_count });
}

//! Builds a mesh-draw closure for one presented frame.
inline auto draw(owned::presenter &win, owned::graphics_pipeline &pipeline, mesh_draw const &drawn) -> draw_mesh_closure
{
  return detail::make_expr_closure(
    detail::draw_t{}, draw_mesh_data{ .win_ = &win, .pipeline_ = &pipeline, .drawn_ = &drawn });
}

struct draw_bind_data
{
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  std::uint32_t vertex_count_{ 0 };
};

using draw_bind_closure = detail::expr_closure<detail::draw_t, draw_bind_data>;

struct draw_mesh_bind_data
{
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  mesh_draw drawn_{};
};

using draw_mesh_bind_closure = detail::expr_closure<detail::draw_t, draw_mesh_bind_data>;

//! Present one frame using borrowable pipeline resources + descriptor set.
inline auto draw(owned::presenter &win,
  handles::graphics_pipeline const &resources,
  VkDescriptorSet set,
  std::uint32_t vertex_count) -> draw_bind_closure
{
  return detail::make_expr_closure(detail::draw_t{},
    draw_bind_data{ .win_ = &win, .resources_ = &resources, .set_ = set, .vertex_count_ = vertex_count });
}

//! Present one indexed mesh frame from borrowed handles.
inline auto
  draw(owned::presenter &win, handles::graphics_pipeline const &resources, VkDescriptorSet set, mesh_draw drawn)
    -> draw_mesh_bind_closure
{
  return detail::make_expr_closure(
    detail::draw_t{}, draw_mesh_bind_data{ .win_ = &win, .resources_ = &resources, .set_ = set, .drawn_ = drawn });
}

//! Present one indexed mesh frame from `handles::mesh`.
inline auto draw(owned::presenter &win,
  handles::graphics_pipeline const &resources,
  VkDescriptorSet set,
  handles::mesh const &buffers) -> draw_mesh_bind_closure
{ return draw(win, resources, set, make_mesh_draw(buffers)); }

/**
 * Builds a closure that presents one frame using multiple graphics pipelines in a single render pass.
 *
 * @param layers Pipelines and vertex counts drawn in order within one pass.
 */
inline auto draw_layers(owned::presenter &win, std::initializer_list<draw_layer> layers) -> draw_layers_closure
{
  return detail::make_expr_closure(
    detail::draw_t{}, draw_layers_data{ .win_ = &win, .layers_ = std::vector<draw_layer>(layers) });
}

struct draw_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  std::uint32_t vertex_count_{ 0 };

  [[nodiscard]] static auto get_env() noexcept -> detail::domain_env { return {}; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    owned::graphics_pipeline *pipeline_{};
    std::uint32_t vertex_count_{};
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn) -> void {
          pipeline_->record_pass(
            drawn.command_buffer_, win_->render_pass(), drawn.framebuffer_, drawn.extent_, vertex_count_);
        },
        receiver_);
    }
  };

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) const & noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .win_ = win_,
      .pipeline_ = pipeline_,
      .vertex_count_ = vertex_count_,
      .receiver_ = std::move(receiver),
    };
  }

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .win_ = win_,
      .pipeline_ = pipeline_,
      .vertex_count_ = vertex_count_,
      .receiver_ = std::move(receiver),
    };
  }
};

struct draw_mesh_sender;
struct draw_layers_sender;
struct draw_bind_sender;
struct draw_mesh_bind_sender;

namespace detail {
  auto make_draw_sender(context_handle state, draw_data data) -> draw_sender;
  auto make_draw_sender(context_handle state, draw_mesh_data closure) -> draw_mesh_sender;
  auto make_draw_sender(context_handle state, draw_layers_data closure) -> draw_layers_sender;
  auto make_draw_sender(context_handle state, draw_bind_data closure) -> draw_bind_sender;
  auto make_draw_sender(context_handle state, draw_mesh_bind_data closure) -> draw_mesh_bind_sender;
}// namespace detail

inline auto detail::make_draw_sender(detail::context_handle state, draw_data data) -> draw_sender
{
  return {
    .state_ = std::move(state), .win_ = data.win_, .pipeline_ = data.pipeline_, .vertex_count_ = data.vertex_count_
  };
}

}// namespace vkexec

namespace vkexec::detail {

// Draw is a submission boundary. Preserve the predecessor as a child operation;
// only successful value completion may create and start the frame operation.
template<class Data, vkexec_predecessor Child, class Env>
[[nodiscard]] auto
  lower_vkexec_sender(stdexec::set_value_t /*tag*/, sender_expr<draw_t, Data, Child> expr, Env const & /*env*/)
{
  auto sched = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(expr.child_));
  return stdexec::let_value(std::move(expr.child_),
    [state = scheduler_access::state(sched), data = std::move(expr.data_)](
      auto &.../*values*/) mutable -> auto { return make_draw_sender(std::move(state), std::move(data)); });
}

}// namespace vkexec::detail

#endif// VKEXEC_GRAPHICS_DRAW_BASIC_HPP
