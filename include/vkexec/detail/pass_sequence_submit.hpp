#ifndef VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP
#define VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP

#include <vkexec/detail/pass_execution.hpp>

#include <exception>

namespace vkexec {

using pass_completion_signatures =
  stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

namespace detail {

#if VKEXEC_HAS_EXCEPTIONS
  template<class... Steps>
  using pass_sequence_completion_signatures = std::conditional_t<(is_native_record_step<Steps> || ...),
    stdexec::completion_signatures<stdexec::set_value_t(),
      stdexec::set_error_t(error),
      stdexec::set_error_t(std::exception_ptr),
      stdexec::set_stopped_t()>,
    pass_completion_signatures>;
#else
  template<class... Steps> using pass_sequence_completion_signatures = pass_completion_signatures;
#endif

  template<class StepStorage, class Receiver> struct pass_sequence_after_gpu_receiver
  {
    using receiver_concept = stdexec::receiver_t;
    Receiver *rcvr_{ nullptr };
    StepStorage *steps_{ nullptr };
    context_handle const *state_{ nullptr };

    auto set_value() && noexcept -> void
    {
      detail::dispatch_host(
        *state_, *rcvr_, [receiver = rcvr_, steps = steps_]() noexcept -> void { complete(*receiver, *steps); });
    }

    static auto complete(Receiver &receiver, StepStorage &steps) noexcept -> void
    {
      if (detail::receiver_stop_requested(receiver)) {
        stdexec::set_stopped(std::move(receiver));
        return;
      }
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        auto completed = detail::run_after_gpu(steps);
        if (!completed) {
          stdexec::set_error(std::move(receiver), std::move(completed.error()));
          return;
        }
        detail::commit_after_gpu(steps);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        stdexec::set_error(std::move(receiver), unexpected_exception_error());
        return;
      }
#endif
      stdexec::set_value(std::move(receiver));
    }

    auto set_error(error err) && noexcept -> void { stdexec::set_error(std::move(*rcvr_), std::move(err)); }
    auto set_stopped() && noexcept -> void { stdexec::set_stopped(std::move(*rcvr_)); }
    [[nodiscard]] auto get_env() const noexcept -> decltype(stdexec::get_env(std::declval<Receiver const &>()))
    { return stdexec::get_env(std::as_const(*rcvr_)); }
  };

  struct sequence_submit_sender
  {
    using sender_concept = stdexec::sender_t;
    using completion_signatures = pass_completion_signatures;

    submit_scope scope_;
    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] auto get_env() const noexcept -> domain_env { return {}; }

    template<class Receiver> struct op_state
    {
      submit_scope scope_;
      Receiver receiver_;
      VkFence fence_{ VK_NULL_HANDLE };

      auto release(VkDevice device) noexcept -> void
      {
        if (fence_ != VK_NULL_HANDLE) { vkDestroyFence(device, fence_, nullptr); }
        fence_ = VK_NULL_HANDLE;
        scope_.release();
      }

      auto fail_submission(VkDevice device, error failure) noexcept -> void
      {
        release(device);
        stdexec::set_error(std::move(receiver_), std::move(failure));
      }

      auto start() noexcept -> void
      {
        if (detail::receiver_stop_requested(receiver_)) {
          scope_.release();
          stdexec::set_stopped(std::move(receiver_));
          return;
        }
        auto facade = context_access::facade(scope_.state_);
        auto *device = facade.device();
#if VKEXEC_HAS_EXCEPTIONS
        try {
#endif
          VkFenceCreateInfo info{};
          info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
          if (auto created = vkCreateFence(device, &info, nullptr, &fence_); created != VK_SUCCESS) {
            fail_submission(device, make_vk_error(created, "vkCreateFence failed"));
            return;
          }
          auto const token = detail::receiver_stop_token(receiver_);
          detail::stop_fn stop;
          if constexpr (!stdexec::unstoppable_token<decltype(token)>) {
            stop = [token]() noexcept -> bool { return token.stop_requested(); };
          }
          auto prepared = detail::context_access::prepare_borrowed_fence_wait(
            facade, std::move(stop), [this, device](std::optional<error> failure, bool stopped) noexcept -> void {
              release(device);
              detail::complete_after_reclaim(std::move(receiver_), std::move(failure), stopped);
            });
          if (!prepared) {
            fail_submission(device, std::move(prepared.error()));
            return;
          }
          std::array<VkCommandBuffer, 1> const commands{ scope_.cmd_ };
          if (auto result = facade.submit(
                queue_submit{ .command_buffers_ = commands, .fence_ = fence_, .queue_ = scope_.queue_.queue_ });
            !result) {
            fail_submission(device, std::move(result.error()));
            return;
          }
          // arm() transfers preallocated storage and cannot fail after submission.
          (*prepared)->arm(fence_);
#if VKEXEC_HAS_EXCEPTIONS
        } catch (...) {
          fail_submission(device, unexpected_exception_error());
        }
#endif
      }
    };

    template<class Receiver> [[nodiscard]] auto connect(Receiver receiver) && -> op_state<Receiver>
    { return op_state<Receiver>{ .scope_ = std::move(scope_), .receiver_ = std::move(receiver) }; }
  };

  template<class StepStorage, class Receiver> struct pass_sequence_op_state;

  template<class... Steps, class Receiver> struct pass_sequence_op_state<std::tuple<Steps...>, Receiver>
  {
    using step_storage_t = std::tuple<Steps...>;
    context_handle state_;
    step_storage_t steps_;
    queue_affinity queue_;
    Receiver receiver_;
    using child_receiver_t = pass_sequence_after_gpu_receiver<step_storage_t, Receiver>;
    using submit_op_t = detail::sequence_submit_sender::op_state<child_receiver_t>;

    std::optional<submit_op_t> submit_op_;

    auto start() noexcept -> void
    {
      if constexpr ((is_native_record_step<Steps> || ...)) {
        if (detail::receiver_stop_requested(receiver_)) {
          stdexec::set_stopped(std::move(receiver_));
          return;
        }
#if VKEXEC_HAS_EXCEPTIONS
        try {
#endif
          auto queued = detail::post_host(state_, [this]() noexcept -> void { record_and_submit(); });
          if (!queued) { stdexec::set_error(std::move(receiver_), std::move(queued.error())); }
#if VKEXEC_HAS_EXCEPTIONS
        } catch (...) {
          stdexec::set_error(std::move(receiver_), std::current_exception());
        }
#endif
      } else {
        record_and_submit();
      }
    }

    auto record_and_submit() noexcept -> void
    {
      if (detail::receiver_stop_requested(receiver_)) {
        stdexec::set_stopped(std::move(receiver_));
        return;
      }
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        if (!state_) {
          stdexec::set_error(
            std::move(receiver_), make_error(errc::invalid_argument, "pass sequence requires a context"));
          return;
        }
        auto facade = context_access::facade(state_);
        auto queue = queue_.value_or(facade.compute_queue_ref());
        auto opened = submit_scope::open(facade, queue);
        if (!opened) {
          stdexec::set_error(std::move(receiver_), std::move(opened.error()));
          return;
        }
        auto scope = expected_take(opened);
        if (auto recorded = record_pass_steps(scope, steps_); !recorded) {
          scope.release();
          stdexec::set_error(std::move(receiver_), std::move(recorded.error()));
          return;
        }
        auto &child = submit_op_.emplace(stdexec::connect(detail::sequence_submit_sender{ .scope_ = std::move(scope) },
          child_receiver_t{ .rcvr_ = &receiver_, .steps_ = &steps_, .state_ = &state_ }));
        stdexec::start(child);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        if constexpr ((is_native_record_step<Steps> || ...)) {
          stdexec::set_error(std::move(receiver_), std::current_exception());
        } else {
          stdexec::set_error(std::move(receiver_), unexpected_exception_error());
        }
      }
#endif
    }
  };

}// namespace detail

}// namespace vkexec

#endif// VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP
