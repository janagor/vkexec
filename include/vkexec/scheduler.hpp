#ifndef VKEXEC_SCHEDULER_HPP
#define VKEXEC_SCHEDULER_HPP

//! \file
//! stdexec scheduler for a context queue, with value completion on the context host agent.

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/domain.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/detail/stop.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>

#include <stdexec/execution.hpp>

#include <chrono>
#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>

namespace vkexec {

class queue_context;
class scheduler;

namespace detail {
  struct scheduler_access;
  [[nodiscard]] auto post_host(queue_context *ctx, host_task_fn task, std::chrono::milliseconds delay = {}) -> status;
  // False means stop was observed at the submission decision.
  [[nodiscard]] auto
    submit_recording(queue_context &ctx, VkCommandBuffer cmd, submission_sync sync, stop_fn stop, done_fn done)
      -> result<bool>;

#if VKEXEC_HAS_EXCEPTIONS
  using execution_completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(),
    stdexec::set_error_t(error),
    stdexec::set_error_t(std::exception_ptr),
    stdexec::set_stopped_t()>;
#else
  using execution_completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;
#endif

  template<class Receiver> auto deliver_completion_error(Receiver &receiver, completion_error failure) noexcept -> void
  {
    if (auto *code = std::get_if<std::error_code>(&failure)) {
      stdexec::set_error(std::move(receiver), error{ .code_ = *code, .detail_ = {} });
      return;
    }
#if VKEXEC_HAS_EXCEPTIONS
    if (auto *exception = std::get_if<std::exception_ptr>(&failure)) {
      stdexec::set_error(std::move(receiver), std::move(*exception));
      return;
    }
    std::terminate();
#else
    // An exception-enabled library worker can report allocation failure to a
    // consumer compiled without exceptions. That sender has only a code channel.
    stdexec::set_error(
      std::move(receiver), error{ .code_ = std::make_error_code(std::errc::not_enough_memory), .detail_ = {} });
#endif
  }

  template<class StopToken> [[nodiscard]] auto observe_stop(StopToken token) -> stop_fn
  {
    if constexpr (stdexec::unstoppable_token<StopToken>) {
      return {};
    } else {
      return [token = std::move(token)]() noexcept -> bool { return token.stop_requested(); };
    }
  }

  template<class Receiver, class Task>
  auto
    dispatch_host(queue_context *state, Receiver &receiver, Task &&task, std::chrono::milliseconds delay = {}) noexcept
    -> void
  {
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      auto queued = post_host(state, std::forward<Task>(task), delay);
      if (!queued) { stdexec::set_error(std::move(receiver), std::move(queued.error())); }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      stdexec::set_error(std::move(receiver), std::current_exception());
    }
#endif
  }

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
    queue_context *state_{ nullptr };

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
   * agent submits a queue marker and delivers `set_value` after timeline retirement.
   * An empty internal state completes with an invalid argument error.
   * A pre-requested stop takes precedence. No scheduling guarantee is made for
   * `set_error` or `set_stopped`.
   */
  struct schedule_sender
  {
    using sender_concept = stdexec::sender_t;
    using completion_signatures = detail::execution_completion_signatures;

    queue_context *state_{ nullptr };

    [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return { .state_ = state_ }; }

    template<class Receiver> struct op_state
    {
      queue_context *state_{ nullptr };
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
          auto result = detail::submit_recording(*state_,
            VK_NULL_HANDLE,
            {},
            detail::observe_stop(token),
            [this](std::optional<detail::completion_error> &&failure) noexcept -> void { finish(std::move(failure)); });
          if (!result) {
            stdexec::set_error(std::move(receiver_), std::move(result.error()));
          } else if (!*result) {
            stdexec::set_stopped(std::move(receiver_));
          }
#if VKEXEC_HAS_EXCEPTIONS
        } catch (...) {
          stdexec::set_error(std::move(receiver_), std::current_exception());
        }
#endif
      }

      auto finish(std::optional<detail::completion_error> failure) noexcept -> void
      {
        if (failure) {
          detail::deliver_completion_error(receiver_, std::move(*failure));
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
    { return op_state<Receiver>{ state_, std::move(receiver) }; }

    template<class Receiver>
    // cppcheck-suppress functionStatic
    [[nodiscard]] auto connect(Receiver receiver) && noexcept(std::is_nothrow_move_constructible_v<Receiver>)
      -> op_state<Receiver>
    { return op_state<Receiver>{ state_, std::move(receiver) }; }
  };

}// namespace detail

/**
 * stdexec scheduler that borrows a queue context.
 *
 * `schedule()` submits a marker to the context queue. Equality compares the
 * context identity.
 *
 * @see queue_context::get_scheduler
 */
class scheduler
{
public:
  //! Returns a sender that completes on this scheduler's host agent.
  [[nodiscard]] auto schedule() const noexcept -> detail::schedule_sender { return { .state_ = state_ }; }

  //! Value completion of schedule() always occurs on this scheduler.
  [[nodiscard]] auto query(stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> scheduler
  { return *this; }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_completion_domain_t<stdexec::set_value_t> /*tag*/) const noexcept
    -> detail::domain
  { return {}; }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] constexpr auto query(stdexec::get_domain_t /*tag*/) const noexcept -> detail::domain { return {}; }

  friend auto operator==(scheduler const &, scheduler const &) noexcept -> bool = default;
  friend struct detail::scheduler_access;

private:
  explicit scheduler(queue_context *state) noexcept : state_(state) {}

  queue_context *state_;
};

namespace detail {
  struct scheduler_access
  {
    [[nodiscard]] static auto state(scheduler const &sched) noexcept -> queue_context * { return sched.state_; }
    [[nodiscard]] static auto make(queue_context *context) noexcept -> scheduler { return scheduler{ context }; }
  };
}// namespace detail

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
inline auto detail::scheduler_env::query(
  stdexec::get_completion_scheduler_t<stdexec::set_value_t> /*tag*/) const noexcept -> scheduler
{ return detail::scheduler_access::make(state_); }

}// namespace vkexec

#endif// VKEXEC_SCHEDULER_HPP
