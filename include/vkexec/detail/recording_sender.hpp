#ifndef VKEXEC_DETAIL_RECORDING_SENDER_HPP
#define VKEXEC_DETAIL_RECORDING_SENDER_HPP

#include <vkexec/detail/pass_sequence_submit.hpp>
#include <vkexec/detail/stdexec_compat.hpp>

#include <exec/sender_for.hpp>

namespace vkexec::detail {

template<static_pass_step... Steps> struct pass_sequence_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = record_completion_signatures;

  context_handle state_;
  std::tuple<Steps...> steps_;
  queue_affinity queue_;

  using step_storage_t = std::tuple<Steps...>;

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return { .state_ = state_, .queue_ = queue_ }; }

  template<class Receiver> using op_state = pass_sequence_op_state<step_storage_t, Receiver>;

  template<class Receiver>
    requires(std::copy_constructible<Steps> && ...)
  [[nodiscard]] auto connect(Receiver receiver) const & noexcept(
    std::is_nothrow_copy_constructible_v<step_storage_t> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .steps_ = steps_,
      .queue_ = queue_,
      .receiver_ = std::move(receiver),
      .submit_op_ = std::nullopt,
    };
  }

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(
    std::is_nothrow_move_constructible_v<step_storage_t> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = std::move(state_),
      .steps_ = std::move(steps_),
      .queue_ = queue_,
      .receiver_ = std::move(receiver),
      .submit_op_ = std::nullopt,
    };
  }
};

template<class T> struct is_pass_sequence_sender : std::false_type
{
};

template<class... Steps> struct is_pass_sequence_sender<pass_sequence_sender<Steps...>> : std::true_type
{
};

template<class T>
inline constexpr bool is_pass_sequence_sender_v = is_pass_sequence_sender<std::remove_cvref_t<T>>::value;

template<class Tag>
concept recording_tag = std::same_as<Tag, on_queue_t> || std::same_as<Tag, native_record_t>;

template<class Sender>
inline constexpr bool sender_binds_recording_queue =
  std::same_as<Sender, schedule_sender> || is_pass_sequence_sender_v<Sender>;

template<class Sender> [[nodiscard]] consteval auto record_queue_is_known() -> bool
{
  using sender_type = std::remove_cvref_t<Sender>;
  if constexpr (sender_binds_recording_queue<sender_type> || exec::sender_for<sender_type, stdexec::continues_on_t>) {
    return true;
  } else if constexpr (exec::sender_for<sender_type, stdexec::then_t>) {
    return record_queue_is_known<stdexec_compat::child_of_t<sender_type>>();
  } else if constexpr (is_sender_expr_v<sender_type>) {
    using traits = sender_expr_traits<sender_type>;
    using tag_type = traits::tag_type;
    using child_type = traits::child_type;
    if constexpr (recording_tag<tag_type>) { return record_queue_is_known<child_type>(); }
  }
  return false;
}

template<static_pass_step Step> struct record_closure : stdexec::sender_adaptor_closure<record_closure<Step>>
{
  VKEXEC_NO_UNIQUE_ADDRESS Step step_;

  template<vkexec_predecessor Sender>
    requires std::constructible_from<std::decay_t<Sender>, Sender>
  [[nodiscard]] auto operator()(Sender &&sender) &&
  { return make_expression(std::forward<Sender>(sender), std::move(step_)); }

  template<vkexec_predecessor Sender>
    requires std::copy_constructible<Step> && std::constructible_from<std::decay_t<Sender>, Sender>
  [[nodiscard]] auto operator()(Sender &&sender) const &
  { return make_expression(std::forward<Sender>(sender), step_); }

private:
  template<class Sender, class Callable> [[nodiscard]] static auto make_expression(Sender &&sender, Callable &&callable)
  {
    static_assert(record_queue_is_known<Sender>(),
      "vkexec::record cannot determine the predecessor's Vulkan queue. Use stdexec::let_value to start a new chain "
      "with stdexec::schedule on the desired Vulkan scheduler.");
    return make_sender_expr(native_record_t{}, std::forward<Callable>(callable), std::forward<Sender>(sender));
  }
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RECORDING_SENDER_HPP
