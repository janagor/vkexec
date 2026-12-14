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
    std::optional<sequence_presentation> presentation_;

    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] auto get_env() const noexcept -> domain_env { return {}; }

    template<class Receiver> struct op_state
    {
      submit_scope scope_;
      Receiver receiver_;
      VkFence fence_{ VK_NULL_HANDLE };
      std::optional<sequence_presentation> presentation_;
      bool presented_{};

      auto release(VkDevice device) noexcept -> void
      {
        if (fence_ != VK_NULL_HANDLE && !presentation_) { vkDestroyFence(device, fence_, nullptr); }
        fence_ = VK_NULL_HANDLE;
        scope_ = {};
      }

      auto release_presentation_fence_generation() noexcept -> void
      {
        if (!presentation_ || !presentation_->sync_.release_fence_generation_) { return; }
        presentation_->sync_.release_fence_generation_();
        presentation_->sync_.release_fence_generation_ = {};
      }

      [[nodiscard]] auto create_sync(context &facade) -> status
      {
        if (presentation_) {
          fence_ = presentation_->sync_.fence_;
          if (auto reset = vkResetFences(facade.device(), 1, &fence_); reset != VK_SUCCESS) {
            return fail(reset, "vkResetFences failed for presentation");
          }
          return {};
        }
        VkFenceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        auto created = vkCreateFence(facade.device(), &info, nullptr, &fence_);
        if (created != VK_SUCCESS) { return fail(created, "vkCreateFence failed"); }
        return {};
      }

      [[nodiscard]] auto submit(context &facade) -> status
      {
        std::array<VkCommandBuffer, 1> commands{ scope_.cmd_ };
        return facade.submit(queue_submit{ .command_buffers_ = commands,
          .waits_ = presentation_ ? std::span<semaphore_submit const>{ &presentation_->sync_.image_available_wait_, 1 }
                                  : std::span<semaphore_submit const>{},
          .signals_ = presentation_
                        ? std::span<semaphore_submit const>{ &presentation_->sync_.render_finished_signal_, 1 }
                        : std::span<semaphore_submit const>{},
          .fence_ = fence_,
          .queue_ = scope_.queue_.queue_ });
      }

      auto start() noexcept -> void
      {
        if (detail::receiver_stop_requested(receiver_)) {
          scope_.release();
          if (presentation_) {
            if (auto abandoned = presentation_->abort_(presentation_abort_state::acquired_only); !abandoned) {
              release_presentation_fence_generation();
              stdexec::set_error(std::move(receiver_), std::move(abandoned.error()));
              return;
            }
          }
          release_presentation_fence_generation();
          stdexec::set_stopped(std::move(receiver_));
          return;
        }
        auto facade = context_access::facade(scope_.state_);
        auto *device = facade.device();
        std::size_t submitted{};
#if VKEXEC_HAS_EXCEPTIONS
        try {
#endif
          if (auto created = create_sync(facade); !created) {
            finish_error(facade, submitted, std::move(created.error()));
            return;
          }
          auto const token = detail::receiver_stop_token(receiver_);
          detail::stop_fn stop;
          if constexpr (!stdexec::unstoppable_token<decltype(token)>) {
            stop = [token]() noexcept -> bool { return token.stop_requested(); };
          }
          auto prepared = detail::context_access::prepare_borrowed_fence_wait(
            facade, std::move(stop), [this, device](std::optional<error> failure, bool stopped) noexcept -> void {
              // finish_job has made its final fence observation. Release the presenter
              // generation before user code so nested presents may reset/reuse the slot.
              release_presentation_fence_generation();
              release(device);
              detail::complete_after_reclaim(std::move(receiver_), std::move(failure), stopped);
            });
          if (!prepared) {
            finish_error(facade, submitted, std::move(prepared.error()));
            return;
          }
          if (auto result = submit(facade); !result) {
            finish_error(facade, submitted, std::move(result.error()));
            return;
          }
          submitted = 1;
          if (presentation_) {
            if (auto present_result = presentation_->present_(); !present_result) {
              finish_error(facade, submitted, std::move(present_result.error()));
              return;
            }
            this->presented_ = true;
          }
          // arm() transfers preallocated storage and cannot fail after submission.
          (*prepared)->arm(fence_);
#if VKEXEC_HAS_EXCEPTIONS
        } catch (...) {
          finish_error(facade, submitted, unexpected_exception_error());
        }
#endif
      }

      auto finish_error(context &facade, std::size_t submitted, error failure) noexcept -> void
      {
        if (submitted != 0) {
          auto const count = static_cast<std::uint32_t>(submitted);
          constexpr std::uint32_t retirement_attempts = 3;
          bool retired = false;
          for (std::uint32_t attempt = 0; attempt < retirement_attempts; ++attempt) {
            VkResult const waited = vkWaitForFences(facade.device(), count, &fence_, VK_TRUE, UINT64_MAX);
            if (waited == VK_SUCCESS || waited == VK_ERROR_DEVICE_LOST) {
              retired = true;
              break;
            }
          }
          if (!retired) { std::terminate(); }
        }
        if (presentation_ && !presented_) {
          auto const abort_state =
            submitted == 1 ? presentation_abort_state::final_submit_completed : presentation_abort_state::acquired_only;
          if (auto abandoned = presentation_->abort_(abort_state); !abandoned) {
            failure = std::move(abandoned.error());
          }
        }
        release_presentation_fence_generation();
        release(facade.device());
        stdexec::set_error(std::move(receiver_), std::move(failure));
      }
    };

    template<class Receiver> [[nodiscard]] auto connect(Receiver receiver) && -> op_state<Receiver>
    {
      return op_state<Receiver>{
        .scope_ = std::move(scope_),
        .receiver_ = std::move(receiver),
        .fence_ = VK_NULL_HANDLE,
        .presentation_ = std::move(presentation_),
        .presented_ = false,
      };
    }
  };

  template<class StepStorage, class Receiver> struct pass_sequence_op_state;

  template<class... Steps, class Receiver> struct pass_sequence_op_state<std::tuple<Steps...>, Receiver>
  {
    using step_storage_t = std::tuple<Steps...>;
    context_handle state_;
    step_storage_t steps_;
    queue_affinity queue_;
    std::optional<sequence_presentation> presentation_;
    Receiver receiver_;
    using child_receiver_t = pass_sequence_after_gpu_receiver<step_storage_t, Receiver>;
    using submit_op_t = detail::sequence_submit_sender::op_state<child_receiver_t>;

    std::optional<submit_op_t> submit_op_;

    template<class Error> auto fail_before_submit(Error failure) noexcept -> void
    {
      if (presentation_) {
        auto abandoned = presentation_->abort_(presentation_abort_state::acquired_only);
        if (presentation_->sync_.release_fence_generation_) {
          presentation_->sync_.release_fence_generation_();
          presentation_->sync_.release_fence_generation_ = {};
        }
        if (!abandoned) {
          stdexec::set_error(std::move(receiver_), std::move(abandoned.error()));
          return;
        }
      }
      stdexec::set_error(std::move(receiver_), std::move(failure));
    }

    [[nodiscard]] auto prepare_presentation(queue_ref queue) -> status
    {
      if (!presentation_) { return {}; }
      if (!same_queue(queue, presentation_->queue_)) {
        return fail(errc::invalid_argument, "presentation requires the graphics queue");
      }
      auto sync = presentation_->prepare_();
      if (!sync) { return fail(sync); }
      presentation_->sync_ = expected_take(sync);
      if (presentation_->sync_.fence_ == VK_NULL_HANDLE
          || presentation_->sync_.image_available_wait_.semaphore_ == VK_NULL_HANDLE
          || presentation_->sync_.render_finished_signal_.semaphore_ == VK_NULL_HANDLE) {
        return fail(errc::invalid_argument, "presentation returned incomplete synchronization");
      }
      return {};
    }

    auto start() noexcept -> void
    {
      if constexpr ((is_native_record_step<Steps> || ...)) {
        if (!presentation_ && detail::receiver_stop_requested(receiver_)) {
          stdexec::set_stopped(std::move(receiver_));
          return;
        }
#if VKEXEC_HAS_EXCEPTIONS
        try {
#endif
          auto queued = detail::post_host(state_, [this]() noexcept -> void { record_and_submit(); });
          if (!queued) { fail_before_submit(std::move(queued.error())); }
#if VKEXEC_HAS_EXCEPTIONS
        } catch (...) {
          fail_before_submit(std::current_exception());
        }
#endif
      } else {
        record_and_submit();
      }
    }

    auto record_and_submit() noexcept -> void
    {
      if (detail::receiver_stop_requested(receiver_)) {
        if (presentation_) {
          if (auto abandoned = presentation_->abort_(presentation_abort_state::acquired_only); !abandoned) {
            stdexec::set_error(std::move(receiver_), std::move(abandoned.error()));
            return;
          }
        }
        stdexec::set_stopped(std::move(receiver_));
        return;
      }
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        if (!state_) {
          fail_before_submit(make_error(errc::invalid_argument, "pass sequence requires a context"));
          return;
        }
        auto facade = context_access::facade(state_);
        auto queue = queue_.value_or(facade.compute_queue_ref());
        if (auto ready = prepare_presentation(queue); !ready) {
          fail_before_submit(std::move(ready.error()));
          return;
        }
        auto opened = submit_scope::open(facade, queue);
        if (!opened) {
          fail_before_submit(std::move(opened.error()));
          return;
        }
        auto scope = expected_take(opened);
        if (auto recorded = record_pass_steps(scope, steps_); !recorded) {
          scope.release();
          fail_before_submit(std::move(recorded.error()));
          return;
        }
        auto &child = submit_op_.emplace(
          stdexec::connect(detail::sequence_submit_sender{ .scope_ = std::move(scope), .presentation_ = presentation_ },
            child_receiver_t{ .rcvr_ = &receiver_, .steps_ = &steps_, .state_ = &state_ }));
        presentation_.reset();
        stdexec::start(child);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        if constexpr ((is_native_record_step<Steps> || ...)) {
          fail_before_submit(std::current_exception());
        } else {
          fail_before_submit(unexpected_exception_error());
        }
      }
#endif
    }
  };

}// namespace detail

}// namespace vkexec

#endif// VKEXEC_DETAIL_PASS_SEQUENCE_SUBMIT_HPP
