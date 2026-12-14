#ifndef VKEXEC_GRAPHICS_PRESENT_HPP
#define VKEXEC_GRAPHICS_PRESENT_HPP

//! \file
//! Swapchain acquisition and presentation for a pass sequence.

#include <vkexec/pass.hpp>
#include <vkexec_graphics/presenter.hpp>

#include <memory>
#include <utility>

namespace vkexec {

namespace detail {

  struct present_graph_t
  {
  };

  template<> inline constexpr bool expression_preserves_recording_queue<present_graph_t> = true;

  struct present_graph_data
  {
    owned::presenter *win_;
    acquired_frame frame_;
    present_options options_;
  };

  // A presented sequence is a predecessor for subsequent work, outside the
  // regular pass_sequence_sender fusion overload.
  template<class Sequence> struct presented_sequence_sender : Sequence
  {
  };

  template<class Sequence>
  inline constexpr bool sender_binds_recording_queue<presented_sequence_sender<Sequence>> = true;

  template<class Sequence>
  [[nodiscard]] auto materialize_pass_chain(pass_chain<presented_sequence_sender<Sequence>> &&chain)
    -> presented_sequence_sender<Sequence>
  { return std::move(chain).pred_; }

  template<class Graph>
    requires is_pass_sequence_sender_v<Graph>
  auto attach_presentation(Graph &graph, present_graph_data const &data) -> void
  {
    sequence_presentation boundary{
      .queue_ = data.win_->ctx().graphics_queue_ref(),
      .image_ = data.frame_.image_,
      .prepare_ = [win = data.win_, frame = data.frame_]() -> result<sequence_presentation_sync> {
        auto sync = win->submission_sync(frame);
        if (!sync) { return fail(sync); }
        auto registration =
          std::make_shared<detail::draw_fence_registration>(detail::context_access::state(win->ctx()));
        win->track_draw_completion(registration);
        return sequence_presentation_sync{ .image_available_wait_ = sync->image_available_wait_,
          .render_finished_signal_ = sync->render_finished_signal_,
          .fence_ = sync->fence_,
          .release_fence_generation_ = [registration]() noexcept -> void {
            registration->released_.store(true, std::memory_order_release);
          } };
      },
      .present_ = [win = data.win_, frame = data.frame_, options = data.options_]() -> status {
        auto presented = win->present_submitted(frame, options);
        if (!presented) { return fail(presented); }
        return {};
      },
      .abort_ = [win = data.win_, frame = data.frame_](
                  presentation_abort_state state) -> status { return win->abandon_frame(frame, state); },
      .sync_ = {},
    };
    graph.presentation_ = std::move(boundary);
  }

  template<class Child, class Env>
  [[nodiscard]] auto
    lower_vkexec_expression(present_graph_t /*tag*/, present_graph_data const &data, Child &&child, Env const &env)
  {
    auto normalized = normalize_vkexec_expression(std::forward<Child>(child), env);
    auto graph = materialize_pass_chain(collect_pass_chain(std::move(normalized), env));
    attach_presentation(graph, data);
    return presented_sequence_sender<decltype(graph)>{ std::move(graph) };
  }

}// namespace detail

/**
 * Attach presentation synchronization to a sequence's single graphics-queue submission.
 * The acquire semaphore is waited at the color-attachment stage and the render-finished
 * semaphore is signaled for presentation. Recording must leave the swapchain image in
 * VK_IMAGE_LAYOUT_PRESENT_SRC_KHR using a render pass or an explicit image barrier.
 * The presenter must outlive the operation. Completion follows GPU retirement.
 * A following `record` starts a new submission after this sequence completes.
 */
[[nodiscard]] inline auto present(owned::presenter &win, acquired_frame frame, present_options options = {})
  -> detail::expr_closure<detail::present_graph_t, detail::present_graph_data>
{
  return detail::make_expr_closure(
    detail::present_graph_t{}, detail::present_graph_data{ .win_ = &win, .frame_ = frame, .options_ = options });
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_PRESENT_HPP
