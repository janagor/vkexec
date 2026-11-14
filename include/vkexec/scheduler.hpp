#ifndef VKEXEC_SCHEDULER_HPP
#define VKEXEC_SCHEDULER_HPP

//! \file
//! stdexec scheduler that completes on a `context` host agent.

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
    {
      return {};
    }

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

  [[nodiscard]] auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> scheduler;

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> domain
  {
    return {};
  }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> domain { return {}; }
};

/**
 * Sender produced by `scheduler::schedule()`.
 *
 * A pre-requested stop completes inline with `set_stopped`. Otherwise the
 * queued task checks for stop again before delivering `set_value` on the host
 * agent. An empty state completes inline with `set_error(errc::invalid_argument)`.
 * A pre-requested stop takes precedence. No scheduling guarantee is made for
 * `set_error` or `set_stopped`.
 */
struct schedule_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

  detail::context_handle state_;

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> struct op_state
  {
    detail::context_handle state_;
    Receiver receiver_;

    auto start() noexcept -> void
    {
      if (detail::receiver_stop_requested(receiver_)) {
        stdexec::set_stopped(std::move(receiver_));
        return;
      }

      if (!state_) {
        stdexec::set_error(
          std::move(receiver_), error{ .code_ = make_error_code(errc::invalid_argument), .detail_ = {} });
        return;
      }

#if VKEXEC_HAS_EXCEPTIONS
      std::optional<status> enqueued;
      try {
        enqueued.emplace(detail::enqueue_host(state_, [this]() noexcept -> void {
          if (detail::receiver_stop_requested(receiver_)) {
            stdexec::set_stopped(std::move(receiver_));
          } else {
            stdexec::set_value(std::move(receiver_));
          }
        }));
      } catch (...) {
        stdexec::set_error(std::move(receiver_), unexpected_exception_error());
        return;
      }
#else
      auto enqueued = detail::enqueue_host(state_, [this]() noexcept -> void {
        if (detail::receiver_stop_requested(receiver_)) {
          stdexec::set_stopped(std::move(receiver_));
        } else {
          stdexec::set_value(std::move(receiver_));
        }
      });
#endif

#if VKEXEC_HAS_EXCEPTIONS
      auto &enqueue_status = *enqueued;
#else
      auto &enqueue_status = enqueued;
#endif
      if (!enqueue_status) { stdexec::set_error(std::move(receiver_), std::move(enqueue_status.error())); }
    }
  };

  template<class Receiver>
  // cppcheck-suppress functionStatic
  [[nodiscard]] auto connect(Receiver receiver) & noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{ state_, std::move(receiver) };
  }

  template<class Receiver>
  // cppcheck-suppress functionStatic
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{ std::move(state_), std::move(receiver) };
  }
};

/**
 * stdexec scheduler bound to a shared context runtime.
 *
 * `schedule()` starts work on the context host agent. Equality compares the
 * underlying runtime state.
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
  [[nodiscard]] auto schedule() const noexcept -> schedule_sender { return schedule_sender{ .state_ = state_ }; }

  //! Value completion of schedule() always occurs on this scheduler.
  [[nodiscard]] auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t>) const noexcept -> scheduler
  {
    return *this;
  }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> domain
  {
    return {};
  }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> domain { return {}; }

  friend auto operator==(scheduler const &lhs, scheduler const &rhs) noexcept -> bool
  {
    return lhs.state_.get() == rhs.state_.get();
  }
  friend struct detail::scheduler_access;

private:
  explicit scheduler(detail::context_handle state) noexcept : state_(std::move(state)) {}
  detail::context_handle state_;
};

namespace detail {
  struct scheduler_access
  {
    [[nodiscard]] static auto state(scheduler const &sched) noexcept -> context_handle { return sched.state_; }
    [[nodiscard]] static auto make(context_handle state) noexcept -> scheduler { return scheduler{ std::move(state) }; }
  };
}// namespace detail

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
inline auto scheduler_env::query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
  -> scheduler
{
  return detail::scheduler_access::make(state_);
}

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
