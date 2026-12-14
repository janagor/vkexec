#ifndef VKEXEC_SCHEDULER_HPP
#define VKEXEC_SCHEDULER_HPP

//! \file
//! stdexec scheduler for a context queue, with value completion on the context host agent.

#include <vkexec/config.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/stop.hpp>
#include <vkexec/domain.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <stdexec/execution.hpp>

#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>

namespace vkexec {

class scheduler;

namespace detail {
  struct scheduler_access;

  template<class Receiver, class Task>
  auto dispatch_host(context_handle const &state, Receiver &receiver, Task &&task) noexcept -> void
  {
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      auto queued = post_host(state, std::forward<Task>(task));
      if (!queued) { stdexec::set_error(std::move(receiver), std::move(queued.error())); }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      stdexec::set_error(std::move(receiver), unexpected_exception_error());
    }
#endif
  }

  /**
   * Sender environment that advertises the vkexec domain but no completion scheduler.
   *
   * Use for senders that are vkexec-domain but do not guarantee where any completion
   * signal is delivered.
   */
  struct domain_env
  {
    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
      -> domain
    { return {}; }

    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> domain { return {}; }
  };

}// namespace detail

/**
 * Attributes for senders whose set_value completion is guaranteed to occur on
 * the context host scheduler.
 *
 * No scheduling guarantee is made for set_error or set_stopped.
 *
 * Also advertises the vkexec `domain` so algorithms can lower to Vulkan-native
 * senders when overloads exist.
 */
struct scheduler_env
{
  detail::context_handle state_;
  // NOLINTNEXTLINE(readability-redundant-member-init) -- default for designated initialization
  std::optional<queue_ref> queue_{};

  [[nodiscard]] auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> scheduler;

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> domain
  { return {}; }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> domain { return {}; }
};

/**
 * Sender produced by `scheduler::schedule()`.
 *
 * A pre-requested stop completes inline with `set_stopped`. Otherwise the host
 * agent submits a fenced queue marker and delivers `set_value` after retirement.
 * An empty state completes with `set_error(errc::invalid_argument)`.
 * A pre-requested stop takes precedence. No scheduling guarantee is made for
 * `set_error` or `set_stopped`.
 */
struct schedule_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;
  // NOLINTNEXTLINE(readability-redundant-member-init) -- default for designated initialization
  std::optional<queue_ref> queue_{};

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return { .state_ = state_, .queue_ = queue_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    std::optional<queue_ref> queue_;
    Receiver receiver_;

    auto start() noexcept -> void
    {
      if (detail::receiver_stop_requested(receiver_)) {
        stdexec::set_stopped(std::move(receiver_));
        return;
      }

      detail::dispatch_host(state_, receiver_, [this]() noexcept -> void { submit(); });
    }

    auto submit() noexcept -> void
    {
      auto const token = detail::receiver_stop_token(receiver_);
      if (detail::stop_requested(token)) {
        stdexec::set_stopped(std::move(receiver_));
        return;
      }
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        detail::stop_fn stop;
        if constexpr (!stdexec::unstoppable_token<decltype(token)>) {
          stop = [token]() noexcept -> bool { return token.stop_requested(); };
        }
        auto facade = detail::context_access::facade(state_);
        auto result = detail::submit_queue_marker(state_,
          queue_.value_or(facade.compute_queue_ref()),
          std::move(stop),
          [this](
            std::optional<error> &&failure, bool stopped) noexcept -> void { finish(std::move(failure), stopped); });
        if (!result) { stdexec::set_error(std::move(receiver_), std::move(result.error())); }
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        stdexec::set_error(std::move(receiver_), unexpected_exception_error());
      }
#endif
    }

    auto finish(std::optional<error> failure, bool stopped) noexcept -> void
    {
      if (failure) {
        stdexec::set_error(std::move(receiver_), std::move(*failure));
      } else if (stopped) {
        stdexec::set_stopped(std::move(receiver_));
      } else {
        detail::dispatch_host(state_, receiver_, [this]() noexcept -> void {
          if (detail::receiver_stop_requested(receiver_)) {
            stdexec::set_stopped(std::move(receiver_));
          } else {
            stdexec::set_value(std::move(receiver_));
          }
        });
      }
    }
  };

  template<class Receiver>
  // cppcheck-suppress functionStatic
  [[nodiscard]] auto connect(Receiver receiver) const & noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  { return op_state<Receiver>{ state_, queue_, std::move(receiver) }; }

  template<class Receiver>
  // cppcheck-suppress functionStatic
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  { return op_state<Receiver>{ std::move(state_), queue_, std::move(receiver) }; }
};

/**
 * stdexec scheduler bound to a shared context runtime.
 *
 * `schedule()` submits a marker to the selected queue. Equality compares the
 * runtime and queue.
 *
 * @see context::get_scheduler, schedule_sender, domain
 */
class scheduler
{
public:
  //! A null context is representable for composition; executing it reports invalid_argument.
  explicit scheduler(context const *ctx) noexcept
    : state_(ctx != nullptr ? detail::context_access::state(*ctx) : detail::context_handle{})
  {}

  //! Returns a sender that completes on this scheduler's host agent.
  [[nodiscard]] auto schedule() const noexcept -> schedule_sender { return { .state_ = state_, .queue_ = queue_ }; }

  //! Value completion of schedule() always occurs on this scheduler.
  [[nodiscard]] auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> scheduler
  { return *this; }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> domain
  { return {}; }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> domain { return {}; }

  friend auto operator==(scheduler const &lhs, scheduler const &rhs) noexcept -> bool
  {
    if (lhs.state_ != rhs.state_) { return false; }
    auto const left = lhs.selected_queue();
    auto const right = rhs.selected_queue();
    return left.queue_ == right.queue_ && left.family_ == right.family_;
  }
  friend struct detail::scheduler_access;

private:
  explicit scheduler(detail::context_handle state, std::optional<queue_ref> queue) noexcept
    : state_(std::move(state)), queue_(queue)
  {}

  [[nodiscard]] auto selected_queue() const noexcept -> queue_ref
  {
    if (queue_) { return *queue_; }
    if (!state_) { return {}; }
    return detail::context_access::facade(state_).compute_queue_ref();
  }

  detail::context_handle state_;
  std::optional<queue_ref> queue_;
};

namespace detail {
  struct scheduler_access
  {
    [[nodiscard]] static auto state(scheduler const &sched) noexcept -> context_handle { return sched.state_; }
    [[nodiscard]] static auto queue(scheduler const &sched) noexcept -> std::optional<queue_ref>
    { return sched.queue_; }
    [[nodiscard]] static auto make(context_handle state, std::optional<queue_ref> queue = {}) noexcept -> scheduler
    { return scheduler{ std::move(state), queue }; }
  };
}// namespace detail

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
inline auto scheduler_env::query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
  -> scheduler
{ return detail::scheduler_access::make(state_, queue_); }

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
inline auto context::get_scheduler() noexcept -> scheduler { return detail::scheduler_access::make(impl_); }

/**
 * True when `Pred` is a sender whose value completion is guaranteed to happen
 * on a `vkexec::scheduler` (not merely a sender associated with vkexec).
 *
 * Used by pass and graphics adaptors to require a scheduler-completing predecessor.
 */
template<class Pred>
concept vkexec_predecessor = stdexec::sender<Pred> && requires(Pred const &pred) {
  { stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(pred)) } -> std::same_as<scheduler>;
};

}// namespace vkexec

#endif// VKEXEC_SCHEDULER_HPP
