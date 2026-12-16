#ifndef VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP
#define VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP

#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/detail/submit_scope.hpp>

#include <exception>
#include <optional>
#include <utility>

namespace vkexec::detail {

template<class StepStorage, class Receiver> struct pass_sequence_op_state
{
  queue_context *state_{ nullptr };
  StepStorage steps_;
  Receiver receiver_;
  submit_scope scope_;

  auto start() noexcept -> void
  {
    if (receiver_stop_requested(receiver_)) {
      stdexec::set_stopped(std::move(receiver_));
      return;
    }
    dispatch_host(state_, receiver_, [this]() noexcept -> void { record_and_submit(); });
  }

  auto record_and_submit() noexcept -> void
  {
    if (receiver_stop_requested(receiver_)) {
      stdexec::set_stopped(std::move(receiver_));
      return;
    }
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      auto opened = submit_scope::open(*state_);
      if (!opened) {
        stdexec::set_error(std::move(receiver_), std::move(opened.error()));
        return;
      }
      scope_ = expected_take(opened);
      auto const info = recording_info(context_access::queue_info(*state_));
      if (auto recorded = record_static_steps(*state_, scope_.cmd_, steps_, info); !recorded) {
        scope_.release();
        stdexec::set_error(std::move(receiver_), std::move(recorded.error()));
        return;
      }
      if (auto ended = scope_.end_recording(); !ended) {
        scope_.release();
        stdexec::set_error(std::move(receiver_), std::move(ended.error()));
        return;
      }
      auto const token = receiver_stop_token(receiver_);
      if (stop_requested(token)) {
        scope_.release();
        stdexec::set_stopped(std::move(receiver_));
        return;
      }
      auto submitted = submit_recording(*state_,
        scope_.cmd_,
        batch_sync(steps_),
        observe_stop(token),
        [this](std::optional<completion_error> &&failure) noexcept -> void { finish(std::move(failure)); });
      if (!submitted) {
        scope_.release();
        stdexec::set_error(std::move(receiver_), std::move(submitted.error()));
      } else if (!*submitted) {
        scope_.release();
        stdexec::set_stopped(std::move(receiver_));
      }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      scope_.release();
      stdexec::set_error(std::move(receiver_), std::current_exception());
    }
#endif
  }

  auto finish(std::optional<completion_error> failure) noexcept -> void
  {
    scope_.release();
    if (failure) {
      deliver_completion_error(receiver_, std::move(*failure));
    } else {
      dispatch_host(state_, receiver_, [this]() noexcept -> void { complete(); });
    }
  }

  auto complete() noexcept -> void
  {
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      if (auto completed = run_after_gpu(steps_); !completed) {
        stdexec::set_error(std::move(receiver_), std::move(completed.error()));
        return;
      }
      if (receiver_stop_requested(receiver_)) {
        stdexec::set_stopped(std::move(receiver_));
        return;
      }
      commit_after_gpu(steps_);
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      stdexec::set_error(std::move(receiver_), std::current_exception());
      return;
    }
#endif
    stdexec::set_value(std::move(receiver_));
  }
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP
