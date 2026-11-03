#ifndef VKEXEC_GRAPHICS_DRAW_HPP
#define VKEXEC_GRAPHICS_DRAW_HPP

#include <vkexec_graphics/draw_layers.hpp>

namespace vkexec {

struct draw_bind_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  std::uint32_t vertex_count_{ 0 };

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{ nullptr };
    handles::graphics_pipeline const *resources_{ nullptr };
    VkDescriptorSet set_{ VK_NULL_HANDLE };
    std::uint32_t vertex_count_{ 0 };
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

        frame const &drawn = **frame_result;
        record_draw_pass(drawn.command_buffer_,
          win_->render_pass(),
          drawn.framebuffer_,
          drawn.extent_,
          resources_->cfg_,
          bind_graphics(*resources_, set_),
          vertex_count_);
        if (auto fence_result = detail::try_end_frame(*win_, drawn); !fence_result) {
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
      .resources_ = resources_,
      .set_ = set_,
      .vertex_count_ = vertex_count_,
      .receiver_ = std::move(receiver),
    };
  }
};

struct draw_bind_async_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  std::uint32_t vertex_count_{ 0 };

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  explicit draw_bind_async_sender(draw_bind_sender snd)
    : state_(std::move(snd.state_)), win_(snd.win_), resources_(snd.resources_), set_(snd.set_),
      vertex_count_(snd.vertex_count_)
  {}

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    handles::graphics_pipeline const *resources_{};
    VkDescriptorSet set_{};
    std::uint32_t vertex_count_{};
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn) -> result<VkFence> {
          record_draw_pass(drawn.command_buffer_,
            win_->render_pass(),
            drawn.framebuffer_,
            drawn.extent_,
            resources_->cfg_,
            bind_graphics(*resources_, set_),
            vertex_count_);
          return detail::try_end_frame(*win_, drawn);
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
      .resources_ = resources_,
      .set_ = set_,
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
      .resources_ = resources_,
      .set_ = set_,
      .vertex_count_ = vertex_count_,
      .receiver_ = std::move(receiver),
    };
  }
};

struct draw_mesh_bind_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  mesh_draw drawn_{};

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{ nullptr };
    handles::graphics_pipeline const *resources_{ nullptr };
    VkDescriptorSet set_{ VK_NULL_HANDLE };
    mesh_draw drawn_{};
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
        record_draw_pass(drawn_frame.command_buffer_,
          win_->render_pass(),
          drawn_frame.framebuffer_,
          drawn_frame.extent_,
          resources_->cfg_,
          bind_graphics(*resources_, set_),
          drawn_);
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
      .resources_ = resources_,
      .set_ = set_,
      .drawn_ = drawn_,
      .receiver_ = std::move(receiver),
    };
  }
};

struct draw_mesh_bind_async_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  owned::presenter *win_{ nullptr };
  handles::graphics_pipeline const *resources_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  mesh_draw drawn_{};

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  explicit draw_mesh_bind_async_sender(draw_mesh_bind_sender snd)
    : state_(std::move(snd.state_)), win_(snd.win_), resources_(snd.resources_), set_(snd.set_), drawn_(snd.drawn_)
  {}

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    owned::presenter *win_{};
    handles::graphics_pipeline const *resources_{};
    VkDescriptorSet set_{};
    mesh_draw drawn_{};
    Receiver receiver_;

    auto start() noexcept -> void
    {
      detail::start_draw_async(
        state_,
        win_,
        [this](frame &drawn_frame) -> result<VkFence> {
          record_draw_pass(drawn_frame.command_buffer_,
            win_->render_pass(),
            drawn_frame.framebuffer_,
            drawn_frame.extent_,
            resources_->cfg_,
            bind_graphics(*resources_, set_),
            drawn_);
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
      .resources_ = resources_,
      .set_ = set_,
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
      .resources_ = resources_,
      .set_ = set_,
      .drawn_ = drawn_,
      .receiver_ = std::move(receiver),
    };
  }
};

inline auto operator|(schedule_sender snd, draw_bind_closure closure) -> draw_bind_sender
{
  return draw_bind_sender{
    .state_ = std::move(snd.state_),
    .win_ = closure.win_,
    .resources_ = closure.resources_,
    .set_ = closure.set_,
    .vertex_count_ = closure.vertex_count_,
  };
}

inline auto operator|(schedule_sender snd, draw_mesh_bind_closure closure) -> draw_mesh_bind_sender
{
  return draw_mesh_bind_sender{
    .state_ = std::move(snd.state_),
    .win_ = closure.win_,
    .resources_ = closure.resources_,
    .set_ = closure.set_,
    .drawn_ = closure.drawn_,
  };
}

[[nodiscard]] inline auto operator|(draw_bind_sender snd, submit_t /*tag*/) -> draw_bind_async_sender
{ return draw_bind_async_sender{ std::move(snd) }; }

[[nodiscard]] inline auto operator|(draw_mesh_bind_sender snd, submit_t /*tag*/) -> draw_mesh_bind_async_sender
{ return draw_mesh_bind_async_sender{ std::move(snd) }; }

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_DRAW_HPP
