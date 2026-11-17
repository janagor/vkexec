#ifndef VKEXEC_GRAPHICS_DRAW_HPP
#define VKEXEC_GRAPHICS_DRAW_HPP

#include <vkexec_graphics/draw_layers.hpp>// IWYU pragma: export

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

  [[nodiscard]] static auto get_env() noexcept -> detail::domain_env { return {}; }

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
        [this](frame &drawn) -> void {
          record_draw_pass(drawn.command_buffer_,
            win_->render_pass(),
            drawn.framebuffer_,
            drawn.extent_,
            resources_->cfg_,
            bind_graphics(*resources_, set_),
            vertex_count_);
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

  [[nodiscard]] static auto get_env() noexcept -> detail::domain_env { return {}; }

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
        [this](frame &drawn_frame) -> void {
          record_draw_pass(drawn_frame.command_buffer_,
            win_->render_pass(),
            drawn_frame.framebuffer_,
            drawn_frame.extent_,
            resources_->cfg_,
            bind_graphics(*resources_, set_),
            drawn_);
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

inline auto detail::make_draw_sender(detail::context_handle state, draw_bind_data closure) -> draw_bind_sender
{
  return draw_bind_sender{
    .state_ = std::move(state),
    .win_ = closure.win_,
    .resources_ = closure.resources_,
    .set_ = closure.set_,
    .vertex_count_ = closure.vertex_count_,
  };
}

inline auto detail::make_draw_sender(detail::context_handle state, draw_mesh_bind_data closure) -> draw_mesh_bind_sender
{
  return draw_mesh_bind_sender{
    .state_ = std::move(state),
    .win_ = closure.win_,
    .resources_ = closure.resources_,
    .set_ = closure.set_,
    .drawn_ = closure.drawn_,
  };
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_DRAW_HPP
