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

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    std::vector<draw_layer> layers_;
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_sync(state_, receiver_, [this]() -> void {
        if (layers_.empty()) {
          stdexec::set_error(
            std::move(receiver_), make_error(errc::invalid_argument, "draw_layers requires at least one layer"));
          return;
        }

        auto frame_result = detail::try_begin_frame(*win_);
        if (!frame_result) {
          stdexec::set_error(std::move(receiver_), std::move(frame_result.error()));
          return;
        }
        if (!frame_result->has_value()) {
          stdexec::set_value(std::move(receiver_));
          return;
        }

        frame const &drawn = **frame_result;
        graphics_pipeline_config const &clear_cfg = layers_.front().pipeline_->config();
        std::array<VkClearValue, graphics_clear_count> const clears = make_clear_values(clear_cfg);

        VkRenderPassBeginInfo rp_begin{};
        rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp_begin.renderPass = win_->render_pass();
        rp_begin.framebuffer = drawn.framebuffer_;
        rp_begin.renderArea.offset = { .x = 0, .y = 0 };
        rp_begin.renderArea.extent = drawn.extent_;
        rp_begin.clearValueCount = graphics_clear_count;
        rp_begin.pClearValues = clears.data();

        vkCmdBeginRenderPass(drawn.command_buffer_, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
        for (draw_layer const &layer : layers_) {
          layer.pipeline_->record_draw(drawn.command_buffer_, drawn.extent_, layer.vertex_count_);
        }
        vkCmdEndRenderPass(drawn.command_buffer_);
        if (auto fence_result = detail::try_end_frame(*win_, drawn); !fence_result) {
          stdexec::set_error(std::move(receiver_), std::move(fence_result.error()));
          return;
        }
        stdexec::set_value(std::move(receiver_));
      });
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

//! Async variant of `draw_layers_sender` (fence-agent completion via `| submit`).
struct draw_layers_async_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  std::vector<draw_layer> layers_;

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  explicit draw_layers_async_sender(draw_layers_sender snd)
    : state_(std::move(snd.state_)), win_(snd.win_), layers_(std::move(snd.layers_))
  {}

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    std::vector<draw_layer> layers_;
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn_frame) -> result<VkFence> {
          if (layers_.empty()) { return fail(errc::invalid_argument, "draw_layers requires at least one layer"); }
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
          return detail::try_end_frame(*win_, drawn_frame);
        },
        receiver_);
    }
  };

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) & noexcept(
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

/**
 * Sender that draws one mesh frame and blocks until present submit completes.
 *
 * @see draw, draw_mesh_async_sender
 */
struct draw_mesh_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  mesh_draw const *drawn_{ nullptr };

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{ nullptr };
    owned::graphics_pipeline *pipeline_{ nullptr };
    mesh_draw const *drawn_{ nullptr };
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_sync(state_, receiver_, [this]() -> void {
        auto frame_result = detail::try_begin_frame(*win_);
        if (!frame_result) {
          stdexec::set_error(std::move(receiver_), std::move(frame_result.error()));
          return;
        }
        if (!frame_result->has_value()) {
          stdexec::set_value(std::move(receiver_));
          return;
        }

        frame const &drawn_frame = **frame_result;
        pipeline_->record_pass(
          drawn_frame.command_buffer_, win_->render_pass(), drawn_frame.framebuffer_, drawn_frame.extent_, *drawn_);
        if (auto fence_result = detail::try_end_frame(*win_, drawn_frame); !fence_result) {
          stdexec::set_error(std::move(receiver_), std::move(fence_result.error()));
          return;
        }
        stdexec::set_value(std::move(receiver_));
      });
    }
  };

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) const noexcept(std::is_nothrow_move_constructible_v<Receiver>)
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

//! Async variant of `draw_mesh_sender` (fence-agent completion via `| submit`).
struct draw_mesh_async_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  owned::graphics_pipeline *pipeline_{ nullptr };
  mesh_draw const *drawn_{ nullptr };

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  explicit draw_mesh_async_sender(draw_mesh_sender snd)
    : state_(std::move(snd.state_)), win_(snd.win_), pipeline_(snd.pipeline_), drawn_(snd.drawn_)
  {}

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
        [this](frame &drawn_frame) -> result<VkFence> {
          pipeline_->record_pass(
            drawn_frame.command_buffer_, win_->render_pass(), drawn_frame.framebuffer_, drawn_frame.extent_, *drawn_);
          return detail::try_end_frame(*win_, drawn_frame);
        },
        receiver_);
    }
  };

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) & noexcept(std::is_nothrow_move_constructible_v<Receiver>)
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

[[nodiscard]] inline auto operator|(draw_sender snd, submit_t /*tag*/) -> draw_async_sender
{ return draw_async_sender{ std::move(snd) }; }

[[nodiscard]] inline auto operator|(draw_mesh_sender snd, submit_t /*tag*/) -> draw_mesh_async_sender
{ return draw_mesh_async_sender{ std::move(snd) }; }

[[nodiscard]] inline auto operator|(draw_layers_sender &&snd, submit_t /*tag*/) -> draw_layers_async_sender
{ return draw_layers_async_sender{ std::move(snd) }; }

[[nodiscard]] inline auto operator|(draw_layers_sender const &snd, submit_t /*tag*/) -> draw_layers_async_sender
{
  return draw_layers_async_sender{ draw_layers_sender{
    .state_ = snd.state_, .win_ = snd.win_, .layers_ = snd.layers_ } };
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_DRAW_LAYERS_HPP
