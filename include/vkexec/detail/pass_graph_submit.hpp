#ifndef VKEXEC_DETAIL_PASS_GRAPH_SUBMIT_HPP
#define VKEXEC_DETAIL_PASS_GRAPH_SUBMIT_HPP

#include <vkexec/detail/graph_submission_sync.hpp>

namespace vkexec {

using pass_graph_completion_signatures =
  stdexec::completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(error), stdexec::set_stopped_t()>;

namespace detail {

  template<class StepStorage, class Receiver> struct pass_graph_after_gpu_receiver
  {
    using receiver_concept = stdexec::receiver_t;
    Receiver *rcvr_{ nullptr };
    StepStorage *steps_{ nullptr };

    auto set_value() && noexcept -> void
    {
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        auto completed = detail::run_after_gpu(*steps_);
        if (!completed) {
          stdexec::set_error(std::move(*rcvr_), std::move(completed.error()));
          return;
        }
        detail::commit_after_gpu(*steps_);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        stdexec::set_error(std::move(*rcvr_), unexpected_exception_error());
        return;
      }
#endif
      stdexec::set_value(std::move(*rcvr_));
    }

    auto set_error(error err) && noexcept -> void { stdexec::set_error(std::move(*rcvr_), std::move(err)); }
    auto set_stopped() && noexcept -> void { stdexec::set_stopped(std::move(*rcvr_)); }
    [[nodiscard]] auto get_env() const noexcept -> decltype(stdexec::get_env(std::declval<Receiver const &>()))
    { return stdexec::get_env(std::as_const(*rcvr_)); }
  };

  [[nodiscard]] constexpr auto
    is_borrowed_graph_fence(std::size_t index, std::size_t scope_count, bool has_presentation) noexcept -> bool
  { return has_presentation && index + std::size_t{ 1 } == scope_count; }

  struct graph_submit_sender
  {
    using sender_concept = stdexec::sender_t;
    using completion_signatures = pass_graph_completion_signatures;

    std::vector<submit_scope> scopes_;
    execution_plan plan_;
    std::optional<graph_presentation> presentation_;

    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] auto get_env() const noexcept -> domain_env { return {}; }

    template<class Receiver> struct op_state
    {
      std::vector<submit_scope> scopes_;
      execution_plan plan_;
      Receiver receiver_;
      std::vector<VkSemaphore> semaphores_;
      prepared_batch_sync batch_sync_;
      std::vector<VkFence> fences_;
      bool timeline_{};
      std::optional<graph_presentation> presentation_;
      bool presented_{};

      auto release(VkDevice device) noexcept -> void
      {
        for (std::size_t index{}; index < fences_.size(); ++index) {
          VkFence fence{ fences_.at(index) };
          if (fence != VK_NULL_HANDLE && !is_borrowed_graph_fence(index, scopes_.size(), presentation_.has_value())) {
            vkDestroyFence(device, fence, nullptr);
          }
        }
        fences_.clear();
        for (VkSemaphore semaphore : semaphores_) {
          if (semaphore != VK_NULL_HANDLE) { vkDestroySemaphore(device, semaphore, nullptr); }
        }
        semaphores_.clear();
        batch_sync_ = {};
        scopes_.clear();
      }

      [[nodiscard]] auto create_sync(context &facade) -> status
      {
        timeline_ = facade.capabilities().timeline_semaphore_ && scopes_.size() > std::size_t{ 1 };
        auto const semaphore_count = timeline_ ? scopes_.size() : graph_dependency_count(plan_);
        semaphores_.reserve(semaphore_count);
        fences_.reserve(scopes_.size());
        for (std::size_t index{}; index < scopes_.size(); ++index) {
          if (presentation_ && index + std::size_t{ 1 } == scopes_.size()) {
            fences_.push_back(presentation_->sync_.fence_);
            continue;
          }
          VkFence fence{ VK_NULL_HANDLE };
          VkFenceCreateInfo fence_info{};
          fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
          if (VkResult const created = vkCreateFence(facade.device(), &fence_info, nullptr, &fence);
            created != VK_SUCCESS) {
            return fail(created, "vkCreateFence failed");
          }
          fences_.push_back(fence);
        }
        for (std::size_t index{}; index < semaphore_count; ++index) {
          VkSemaphore semaphore{ VK_NULL_HANDLE };
          VkSemaphoreTypeCreateInfo type_info{};
          type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
          type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
          VkSemaphoreCreateInfo semaphore_info{};
          semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
          semaphore_info.pNext = timeline_ ? &type_info : nullptr;
          if (VkResult const created = vkCreateSemaphore(facade.device(), &semaphore_info, nullptr, &semaphore);
            created != VK_SUCCESS) {
            return fail(created, "vkCreateSemaphore failed");
          }
          semaphores_.push_back(semaphore);
        }
        return {};
      }

      [[nodiscard]] auto submit_batch(context &facade, std::size_t index) -> status
      {
        auto const &scope = scopes_.at(index);
        std::array<VkCommandBuffer, 1> const commands{ scope.cmd_ };
        if (presentation_ && index + std::size_t{ 1 } == scopes_.size()) {
          VkFence fence{ fences_.at(index) };
          if (VkResult const reset = vkResetFences(facade.device(), 1, &fence); reset != VK_SUCCESS) {
            return fail(reset, "vkResetFences failed for graph presentation");
          }
        }
        return facade.submit(queue_submit{
          .command_buffers_ = commands,
          .waits_ = batch_sync_.waits_for(index),
          .signals_ = batch_sync_.signals_for(index),
          .fence_ = fences_.at(index),
          .queue_ = scope.queue_.queue_,
        });
      }

      auto start() noexcept -> void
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
        auto facade = context_access::facade(scopes_.front().state_);
        auto *device = facade.device();
        std::size_t submitted{};
#if VKEXEC_HAS_EXCEPTIONS
        try {
#endif
          if (auto created = create_sync(facade); !created) {
            finish_error(facade, submitted, std::move(created.error()));
            return;
          }
          batch_sync_ = prepare_batch_sync(plan_,
            semaphores_,
            timeline_,
            presentation_ ? &presentation_->sync_.image_available_wait_ : nullptr,
            presentation_ ? &presentation_->sync_.render_finished_signal_ : nullptr);
          for (std::size_t index{}; index < scopes_.size(); ++index) {
            auto submitted_status = submit_batch(facade, index);
            if (!submitted_status) {
              finish_error(facade, submitted, std::move(submitted_status.error()));
              return;
            }
            ++submitted;
          }
          if (presentation_) {
            if (auto present_result = presentation_->present_(); !present_result) {
              finish_error(facade, submitted, std::move(present_result.error()));
              return;
            }
            this->presented_ = true;
          }
          auto const token = detail::receiver_stop_token(receiver_);
          VkFence terminal_fence{ fences_.back() };
          fences_.back() = VK_NULL_HANDLE;
          status enqueued;
#if VKEXEC_HAS_EXCEPTIONS
          try {
#endif
            auto completed = [this, device](std::optional<error> wait_error, bool stopped) mutable noexcept -> void {
              release(device);
              detail::complete_after_reclaim(std::move(receiver_), std::move(wait_error), stopped);
            };
            if (presentation_) {
              enqueued = ::vkexec::detail::context_access::enqueue_borrowed_fence_wait(
                facade, terminal_fence, token, std::move(completed));
            } else {
              enqueued = ::vkexec::detail::context_access::enqueue_fence_wait(
                facade, VK_NULL_HANDLE, terminal_fence, token, std::move(completed));
            }
#if VKEXEC_HAS_EXCEPTIONS
          } catch (...) {
            fences_.back() = terminal_fence;
            throw;
          }
#endif
          if (!enqueued) { return; }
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
            VkResult const waited = vkWaitForFences(facade.device(), count, fences_.data(), VK_TRUE, UINT64_MAX);
            if (waited == VK_SUCCESS || waited == VK_ERROR_DEVICE_LOST) {
              retired = true;
              break;
            }
          }
          if (!retired) { std::terminate(); }
        }
        if (presentation_ && !presented_) {
          auto const abort_state = submitted == scopes_.size() ? presentation_abort_state::final_submit_completed
                                                               : presentation_abort_state::acquired_only;
          if (auto abandoned = presentation_->abort_(abort_state); !abandoned) {
            failure = std::move(abandoned.error());
          }
        }
        release(facade.device());
        stdexec::set_error(std::move(receiver_), std::move(failure));
      }
    };

    template<class Receiver> [[nodiscard]] auto connect(Receiver receiver) && -> op_state<Receiver>
    {
      return op_state<Receiver>{
        .scopes_ = std::move(scopes_),
        .plan_ = std::move(plan_),
        .receiver_ = std::move(receiver),
        .semaphores_ = {},
        .batch_sync_ = {},
        .fences_ = {},
        .timeline_ = false,
        .presentation_ = std::move(presentation_),
        .presented_ = false,
      };
    }
  };

  template<class StepStorage, class Receiver> struct pass_graph_op_state
  {
    context_handle state_;
    StepStorage steps_;
    std::vector<queue_affinity> step_queues_;
    std::vector<std::vector<std::size_t>> step_predecessors_;
    std::optional<graph_presentation> presentation_;
    Receiver receiver_;
    using child_receiver_t = pass_graph_after_gpu_receiver<StepStorage, Receiver>;
    using fence_sender_t = detail::graph_submit_sender;
    using completion_sender_t =
      decltype(stdexec::continues_on(std::declval<fence_sender_t>(), std::declval<scheduler>()));
    using submit_op_t =
      decltype(stdexec::connect(std::declval<completion_sender_t>(), std::declval<child_receiver_t>()));

    // stdexec's operation state can contain implementation types with internal linkage.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
    struct submit_op_holder
    {
      submit_op_t op_;
      submit_op_holder(detail::graph_submit_sender sender, scheduler sched, child_receiver_t child)
        : op_(stdexec::connect(stdexec::continues_on(std::move(sender), std::move(sched)), std::move(child)))
      {}
      ~submit_op_holder() = default;
      submit_op_holder(submit_op_holder const &) = delete;
      auto operator=(submit_op_holder const &) -> submit_op_holder & = delete;
      submit_op_holder(submit_op_holder &&) = delete;
      auto operator=(submit_op_holder &&) -> submit_op_holder & = delete;
    };
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    std::optional<submit_op_holder> submit_op_;

    auto fail_before_submit(error failure) noexcept -> void
    {
      if (presentation_) {
        if (auto abandoned = presentation_->abort_(presentation_abort_state::acquired_only); !abandoned) {
          failure = std::move(abandoned.error());
        }
      }
      stdexec::set_error(std::move(receiver_), std::move(failure));
    }

    [[nodiscard]] auto prepare_presentation(execution_plan const &plan) -> status
    {
      if (!presentation_) { return {}; }
      if (plan.batches_.empty() || !detail::same_queue(plan.batches_.back().queue_, presentation_->queue_)) {
        return fail(errc::invalid_argument, "presentation requires a final batch on the presenter's graphics queue");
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

    [[nodiscard]] auto prepare_terminal(context &facade, execution_plan &plan, std::vector<submit_scope> &scopes)
      -> status
    {
      if (step_predecessors_.empty()) { return {}; }
      auto sinks = detail::terminal_batches(plan);
      if (presentation_) {
        auto const final_index = plan.batches_.size() - std::size_t{ 1 };
        for (std::size_t const index : sinks) {
          if (index != final_index) { plan.batches_.back().predecessors_.push_back(index); }
        }
        return {};
      }
      if (sinks.size() <= std::size_t{ 1 }) { return {}; }
      detail::execution_batch join{ .queue_ = facade.compute_queue_ref(),
        .first_step_ = detail::pass_step_count(steps_),
        .end_step_ = detail::pass_step_count(steps_),
        .predecessors_ = std::move(sinks) };
      auto opened = submit_scope::open(facade, join.queue_);
      if (!opened) { return fail(opened); }
      scopes.push_back(expected_take(opened));
      VKEXEC_TRY(scopes.back().end_recording());
      plan.batches_.push_back(std::move(join));
      return {};
    }

    auto start() noexcept -> void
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
          fail_before_submit(make_error(errc::invalid_argument, "pass graph requires a context"));
          return;
        }
        auto facade = context_access::facade(state_);
        auto planned =
          detail::prepare_graph(facade, steps_, step_queues_, step_predecessors_, facade.compute_queue_ref());
        if (!planned) {
          fail_before_submit(std::move(planned.error()));
          return;
        }
        if (auto ready = prepare_presentation(planned->execution_); !ready) {
          fail_before_submit(std::move(ready.error()));
          return;
        }
        auto prepared =
          detail::record_execution(state_, *planned, steps_, presentation_ ? presentation_->image_ : VK_NULL_HANDLE);
        if (!prepared) {
          fail_before_submit(std::move(prepared.error()));
          return;
        }
        auto scopes = expected_take(prepared);
        if (auto terminal = prepare_terminal(facade, planned->execution_, scopes); !terminal) {
          fail_before_submit(std::move(terminal.error()));
          return;
        }
        auto &child = submit_op_.emplace(detail::graph_submit_sender{ .scopes_ = std::move(scopes),
                                           .plan_ = std::move(planned->execution_),
                                           .presentation_ = std::move(presentation_) },
          scheduler_access::make(state_),
          child_receiver_t{ .rcvr_ = &receiver_, .steps_ = &steps_ });
        stdexec::start(child.op_);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        fail_before_submit(unexpected_exception_error());
      }
#endif
    }
  };

}// namespace detail

}// namespace vkexec

#endif// VKEXEC_DETAIL_PASS_GRAPH_SUBMIT_HPP
