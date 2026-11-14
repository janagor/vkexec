#ifndef VKEXEC_SYNC_WAIT_HPP
#define VKEXEC_SYNC_WAIT_HPP

//! \file
//! Blocking wait helpers for vkexec senders (`sync_wait`, `try_sync_wait`, …).

#include <vkexec/config.hpp>
#include <vkexec/detail/stdexec_compat.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sync_wait_outcome.hpp>

#include <stdexec/execution.hpp>

#include <cstdlib>
#if VKEXEC_HAS_EXCEPTIONS
#include <exception>
#endif
#include <optional>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vkexec {

namespace detail {

#if VKEXEC_HAS_EXCEPTIONS
  [[noreturn]] inline auto throw_error(error const &err) -> void
  {
    if (err.detail_.empty()) { throw std::system_error(err.code_); }
    throw std::system_error(err.code_, err.detail_);
  }
#endif

  struct sync_wait_env
  {
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] constexpr auto query(stdexec::get_scheduler_t /*query*/) const noexcept
      -> stdexec::run_loop::scheduler
    { return loop_->get_scheduler(); }

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] constexpr auto query(stdexec::get_start_scheduler_t /*query*/) const noexcept
      -> stdexec::run_loop::scheduler
    { return loop_->get_scheduler(); }

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] constexpr auto query(stdexec::get_delegation_scheduler_t /*query*/) const noexcept
      -> stdexec::run_loop::scheduler
    { return loop_->get_scheduler(); }

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] static constexpr auto query(stdexec_compat::root_t /*query*/) noexcept -> bool { return true; }

    stdexec::run_loop *loop_{ nullptr };
  };

  struct sync_wait_state
  {
    std::optional<error> wait_error_;
    bool stopped_{ false };
    stdexec::run_loop loop_;
  };

  template<class... Values> struct sync_wait_receiver
  {
    using receiver_concept = stdexec::receiver_t;

    sync_wait_state *state_{ nullptr };
    std::optional<std::tuple<Values...>> *values_{ nullptr };

    template<class... As> auto set_value(As &&...args) noexcept -> void
    {
#if VKEXEC_HAS_EXCEPTIONS
      try {
        values_->emplace(std::forward<As>(args)...);
      } catch (...) {
        state_->wait_error_ = unexpected_exception_error();
      }
#else
      values_->emplace(std::forward<As>(args)...);
#endif
      state_->loop_.finish();
    }

    auto set_error(error &&err) noexcept -> void
    {
      state_->wait_error_ = std::move(err);
      state_->loop_.finish();
    }

    auto set_error(error const &err) noexcept -> void
    {
#if VKEXEC_HAS_EXCEPTIONS
      try {
        state_->wait_error_.emplace(err);
      } catch (...) {
        state_->wait_error_ = unexpected_exception_error();
      }
#else
      state_->wait_error_.emplace(err);
#endif
      state_->loop_.finish();
    }

    // stdexec adaptors (then, etc.) still advertise exception_ptr even under -fno-exceptions.
    auto set_error(std::exception_ptr const & /*exception*/) noexcept -> void
    {
      state_->wait_error_ = unexpected_exception_error();
      state_->loop_.finish();
    }

    auto set_stopped() noexcept -> void
    {
      state_->stopped_ = true;
      state_->loop_.finish();
    }

    [[nodiscard]] auto get_env() const noexcept -> sync_wait_env { return sync_wait_env{ &state_->loop_ }; }
  };

  template<class... Ts> using decayed_tuple_t = std::tuple<std::decay_t<Ts>...>;

  template<class... Ts> using decayed_sync_wait_receiver_t = sync_wait_receiver<std::decay_t<Ts>...>;

  template<class CvSender>
  using sync_wait_value_tuple_t =
    stdexec::value_types_of_t<CvSender, sync_wait_env, decayed_tuple_t, std::type_identity_t>;

  template<class Tuple> struct sync_wait_outcome_from_tuple;

  template<class... Values> struct sync_wait_outcome_from_tuple<std::tuple<Values...>>
  {
    using type = sync_wait_outcome<Values...>;
  };

  // The dependent ::type names the outcome; without typename this aliases the trait itself.
  // NOLINTNEXTLINE(readability-redundant-typename)
  template<class Tuple> using sync_wait_outcome_from_tuple_t = typename sync_wait_outcome_from_tuple<Tuple>::type;

  template<class CvSender>
  using sync_wait_outcome_t = sync_wait_outcome_from_tuple_t<sync_wait_value_tuple_t<CvSender>>;

  template<class CvSender>
  using sync_wait_receiver_t =
    stdexec::value_types_of_t<CvSender, sync_wait_env, decayed_sync_wait_receiver_t, std::type_identity_t>;

  template<class CvSender>
  concept sync_waitable_sender =
    stdexec::sender_in<CvSender, sync_wait_env> && stdexec::sender_to<CvSender, sync_wait_receiver_t<CvSender>>;

  template<sync_waitable_sender CvSender>
  auto sync_wait_outcome_impl(CvSender &&sender) -> sync_wait_outcome_t<CvSender>
  {
    sync_wait_state state{};
    std::optional<sync_wait_value_tuple_t<CvSender>> values{};

    auto operation =
      stdexec::connect(std::forward<CvSender>(sender), sync_wait_receiver_t<CvSender>{ &state, &values });
    stdexec::start(operation);
#if defined(__GNUC__) && !defined(__clang__)
    // GCC -Wnull-dereference false positive on inlined stdexec::run_loop task dispatch.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
    state.loop_.run();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    if (state.wait_error_) {
      return { .values_ = std::nullopt, .error_ = std::move(state.wait_error_), .stopped_ = false };
    }
    if (state.stopped_) { return { .values_ = std::nullopt, .error_ = std::nullopt, .stopped_ = true }; }
    return { .values_ = std::move(values), .error_ = std::nullopt, .stopped_ = false };
  }

}// namespace detail

/**
 * Blocks until `sender` completes.
 *
 * Throws `std::system_error` on `set_error` when exceptions are available,
 * otherwise terminates. Returns a disengaged optional on `set_stopped`.
 *
 * @param sender Sender to start and wait for.
 */
template<detail::sync_waitable_sender Sender>
[[nodiscard]] auto sync_wait(Sender &&sender) -> std::optional<detail::sync_wait_value_tuple_t<Sender>>
{
  auto outcome = detail::sync_wait_outcome_impl(std::forward<Sender>(sender));
  if (outcome.failed()) {
#if VKEXEC_HAS_EXCEPTIONS
    detail::throw_error(outcome.take_error());
#else
    std::terminate();
#endif
  }
  return std::move(outcome.values_);
}

/**
 * Blocks until `sender` completes and returns sender error completion as an outcome.
 *
 * Prefer this in tests and `-fno-exceptions` call sites that must inspect errors.
 *
 * @param sender Sender to start and wait for.
 */
template<detail::sync_waitable_sender Sender>
[[nodiscard]] auto wait_outcome(Sender &&sender) -> detail::sync_wait_outcome_t<Sender>
{ return detail::sync_wait_outcome_impl(std::forward<Sender>(sender)); }

//! Compatibility spelling for wait_outcome().
template<detail::sync_waitable_sender Sender>
[[nodiscard]] auto try_sync_wait(Sender &&sender) -> detail::sync_wait_outcome_t<Sender>
{ return wait_outcome(std::forward<Sender>(sender)); }

/**
 * Blocks until `sender` completes and unwraps its single value completion.
 *
 * @param sender Sender that completes with exactly one value type.
 * @return The unwrapped value, or `result` failure on error/stop.
 */
template<detail::sync_waitable_sender Sender>
[[nodiscard]] auto try_sync_wait_value(Sender &&sender)
  -> result<detail::sync_unwrapped_value_t<detail::sync_wait_value_tuple_t<Sender>>>
{
  auto outcome = try_sync_wait(std::forward<Sender>(sender));
  if (outcome.failed()) { return unexpected(outcome.take_error()); }
  if (outcome.stopped_ || !outcome.values_.has_value()) {
    return fail(errc::cancelled, "sender completed with set_stopped");
  }
  return detail::take_sync_value(std::move(*outcome.values_));
}

/**
 * Blocks until `sender` completes and returns its single value.
 *
 * Throws `std::system_error` on failure/stop when exceptions are enabled; otherwise
 * calls `std::terminate`.
 *
 * @param sender Sender that completes with exactly one value type.
 */
template<detail::sync_waitable_sender Sender>
[[nodiscard]] auto sync_wait_value(Sender &&sender)
  -> detail::sync_unwrapped_value_t<detail::sync_wait_value_tuple_t<Sender>>
{
  auto outcome = try_sync_wait_value(std::forward<Sender>(sender));
  if (!outcome) {
#if VKEXEC_HAS_EXCEPTIONS
    detail::throw_error(outcome.error());
#else
    std::terminate();
#endif
  }
  return std::move(*outcome);
}

}// namespace vkexec

#endif// VKEXEC_SYNC_WAIT_HPP
