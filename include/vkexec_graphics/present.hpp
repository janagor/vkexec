#ifndef VKEXEC_GRAPHICS_PRESENT_HPP
#define VKEXEC_GRAPHICS_PRESENT_HPP

//! \file
//! Swapchain acquisition and presentation for a pass graph.

#include <vkexec/pass.hpp>
#include <vkexec_graphics/presenter.hpp>

#include <utility>

namespace vkexec {

namespace detail {

  struct present_graph_t
  {
  };

  struct present_graph_data
  {
    owned::presenter *win_;
    acquired_frame frame_;
    present_options options_;
  };

  template<class Graph>
    requires is_pass_graph_sender_v<Graph>
  auto attach_presentation(Graph &graph, present_graph_data const &data) -> void
  {
    graph_presentation boundary{
      .queue_ = data.win_->ctx().graphics_queue_ref(),
      .image_ = data.frame_.image_,
      .prepare_ = [win = data.win_, frame = data.frame_]() -> result<graph_presentation_sync> {
        auto sync = win->submission_sync(frame);
        if (!sync) { return fail(sync); }
        return graph_presentation_sync{ .image_available_wait_ = sync->image_available_wait_,
          .render_finished_signal_ = sync->render_finished_signal_,
          .fence_ = sync->fence_ };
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
  [[nodiscard]] auto lower_vkexec_sender(stdexec::set_value_t /*tag*/,
    sender_expr<present_graph_t, present_graph_data, Child> expr,
    Env const &env)
    -> decltype(materialize_pass_chain(
      collect_pass_chain(normalize_vkexec_expression(std::move(expr.child_), env), env)))
  {
    auto normalized = normalize_vkexec_expression(std::move(expr.child_), env);
    auto graph = materialize_pass_chain(collect_pass_chain(std::move(normalized), env));
    attach_presentation(graph, expr.data_);
    return graph;
  }

}// namespace detail

/**
 * Presents an acquired frame after all graph batches have been submitted.
 * The final graph batch must run on the presenter's graphics queue and record
 * `frame.image_` only as a color attachment in that final batch. No earlier
 * batch may access that image. The graph waits for image acquisition at the
 * color-attachment stage on that batch, signals presentation when it finishes,
 * and completes after its fence. The final render pass must leave the image
 * in `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`.
 *
 * Acquire with `win.acquire_frame()` and pipe the resulting graph into
 * `present(win, *frame)`. The presenter must outlive the graph operation.
 */
[[nodiscard]] inline auto present(owned::presenter &win, acquired_frame frame, present_options options = {})
  -> detail::expr_closure<detail::present_graph_t, detail::present_graph_data>
{
  return detail::make_expr_closure(
    detail::present_graph_t{}, detail::present_graph_data{ .win_ = &win, .frame_ = frame, .options_ = options });
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_PRESENT_HPP
