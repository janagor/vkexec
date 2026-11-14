#ifndef VKEXEC_GRAPHICS_DRAW_LAYERS_HPP
#define VKEXEC_GRAPHICS_DRAW_LAYERS_HPP

#include <vkexec_graphics/draw_basic.hpp>

namespace vkexec {

struct draw_layers_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  std::vector<draw_layer> layers_;

  [[nodiscard]] auto get_env() const noexcept -> detail::domain_env { return {}; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    std::vector<draw_layer> layers_;
    Receiver receiver_;

    auto start() noexcept -> void
    {
      if (layers_.empty() && !detail::receiver_stop_requested(receiver_)) {
        stdexec::set_error(
          std::move(receiver_), error{ .code_ = make_error_code(errc::invalid_argument), .detail_ = {} });
        return;
      }
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn_frame) -> void {
          graphics_pipeline_config const &clear_cfg = layers_.front().pipeline_->config();
          std::array<VkClearValue, graphics_clear_count> const clears = make_clear_values(clear_cfg);

          VkRenderPassBeginInfo rp_begin{};
          rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
          rp_begin.renderPass = win_->render_pass();
          rp_begin.framebuffer = drawn_frame.framebuffer_;
          rp_begin.renderArea.offset = { .x = 0, .y = 0 };
          rp_begin.renderArea.extent = drawn_frame.extent_;
          rp_begin.clearValueCount = graphics_clear_count;
          rp_begin.pClearValues = clears.data();

          vkCmdBeginRenderPass(drawn_frame.command_buffer_, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
          for (draw_layer const &layer : layers_) {
            layer.pipeline_->record_draw(drawn_frame.command_buffer_, drawn_frame.extent_, layer.vertex_count_);
          }
          vkCmdEndRenderPass(drawn_frame.command_buffer_);
        },
        receiver_);
    }
  };

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) const & noexcept(
    std::is_nothrow_copy_constructible_v<std::vector<draw_layer>> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .win_ = win_,
      .layers_ = layers_,
      .receiver_ = std::move(receiver),
    };
  }

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(
    std::is_nothrow_move_constructible_v<std::vector<draw_layer>> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .win_ = win_,
      .layers_ = std::move(layers_),
      .receiver_ = std::move(receiver),
    };
  }
};

inline auto operator|(schedule_sender snd, draw_closure closure) -> draw_sender
{
  return draw_sender{
    .state_ = std::move(snd.state_),
    .win_ = closure.win_,
    .pipeline_ = closure.pipeline_,
    .vertex_count_ = closure.vertex_count_,
  };
}

struct draw_mesh_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  mesh_draw const *drawn_{ nullptr };

  [[nodiscard]] auto get_env() const noexcept -> detail::domain_env { return {}; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    owned::graphics_pipeline *pipeline_{};
    mesh_draw const *drawn_{};
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn_frame) -> void {
          pipeline_->record_pass(
            drawn_frame.command_buffer_, win_->render_pass(), drawn_frame.framebuffer_, drawn_frame.extent_, *drawn_);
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
      .drawn_ = drawn_,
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
      .drawn_ = drawn_,
      .receiver_ = std::move(receiver),
    };
  }
};

inline auto operator|(schedule_sender snd, draw_mesh_closure closure) -> draw_mesh_sender
{
  return draw_mesh_sender{
    .state_ = std::move(snd.state_),
    .win_ = closure.win_,
    .pipeline_ = closure.pipeline_,
    .drawn_ = closure.drawn_,
  };
}

inline auto operator|(schedule_sender snd, draw_layers_closure closure) -> draw_layers_sender
{
  return draw_layers_sender{
    .state_ = std::move(snd.state_), .win_ = closure.win_, .layers_ = std::move(closure.layers_)
  };
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_DRAW_LAYERS_HPP
