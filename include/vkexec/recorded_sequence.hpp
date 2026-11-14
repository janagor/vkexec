#ifndef VKEXEC_RECORDED_SEQUENCE_HPP
#define VKEXEC_RECORDED_SEQUENCE_HPP

#include <vkexec/detail/pass_execution.hpp>

#include <cstdint>

namespace vkexec {

//! Owns recording resources until explicit retirement. Does not own Vulkan commands.
class recorded_sequence
{
  struct storage
  {
    detail::context_handle state_;
    detail::pass_cleanup cleanup_;
    explicit storage(detail::context_handle value) : state_(std::move(value)) {}
    storage(storage const &) = delete;
    auto operator=(storage const &) -> storage & = delete;
    storage(storage &&) = delete;
    auto operator=(storage &&) -> storage & = delete;
    virtual ~storage() = default;
    virtual auto finish() -> status = 0;
    auto release() noexcept -> void
    {
#if VKEXEC_HAS_EXCEPTIONS
      try {
#endif
        auto ctx = detail::context_access::facade(state_);
        cleanup_.release(ctx);
#if VKEXEC_HAS_EXCEPTIONS
      } catch (...) {
        std::terminate();
      }
#endif
    }
  };
  template<class Steps> struct model final : storage
  {
    Steps steps_;
    model(detail::context_handle state, Steps value) : storage(std::move(state)), steps_(std::move(value)) {}
    auto finish() -> status override
    {
      VKEXEC_TRY(detail::run_after_gpu(steps_));
      detail::commit_after_gpu(steps_);
      return {};
    }
  };
  std::unique_ptr<storage> storage_;
  enum class lifecycle : std::uint8_t { retired, recorded, submitted };
  lifecycle lifecycle_{ lifecycle::retired };

public:
  recorded_sequence() = default;
  recorded_sequence(recorded_sequence const &) = delete;
  auto operator=(recorded_sequence const &) -> recorded_sequence & = delete;
  recorded_sequence(recorded_sequence &&other) noexcept
    : storage_(std::move(other.storage_)), lifecycle_(std::exchange(other.lifecycle_, lifecycle::retired))
  {}
  auto operator=(recorded_sequence &&other) noexcept -> recorded_sequence &
  {
    if (this != &other) {
      require_retired();
      storage_ = std::move(other.storage_);
      lifecycle_ = std::exchange(other.lifecycle_, lifecycle::retired);
    }
    return *this;
  }
  ~recorded_sequence() { require_retired(); }

  //! Required after successful submission, including synchronous submit-and-wait.
  //! Prevents abandon(); the caller must subsequently confirm completion.
  [[nodiscard]] auto mark_submitted() -> status
  {
    if (lifecycle_ != lifecycle::recorded) {
      return fail(errc::invalid_argument, "recording is not awaiting submission");
    }
    lifecycle_ = lifecycle::submitted;
    return {};
  }

  //! Precondition: GPU use has completed. Runs success callbacks exactly once.
  [[nodiscard]] auto complete() -> status
  {
    if (lifecycle_ != lifecycle::submitted) {
      return fail(errc::invalid_argument, "complete requires a submitted recording");
    }
    auto owned = std::move(storage_);
    lifecycle_ = lifecycle::retired;
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      auto completed = owned->finish();
      if (!completed) {
        owned->release();
        return completed;
      }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      owned->release();
      return unexpected(unexpected_exception_error());
    }
#endif
    owned->release();
    return {};
  }

  //! Precondition: caller discarded/reset the command buffer without submitting it.
  [[nodiscard]] auto abandon() -> status
  {
    if (lifecycle_ != lifecycle::recorded) {
      return fail(errc::invalid_argument, "abandon requires an unsubmitted recording");
    }
    auto owned = std::move(storage_);
    lifecycle_ = lifecycle::retired;
    owned->release();
    return {};
  }

  template<class Steps>
  [[nodiscard]] static auto record(context &ctx, VkCommandBuffer cmd, queue_ref queue, Steps steps)
    -> result<recorded_sequence>
  {
    auto owned = std::make_unique<model<Steps>>(detail::context_access::state(ctx), std::move(steps));
    status recorded;
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      recorded = detail::record_external(ctx, cmd, queue, owned->steps_, owned->cleanup_);
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      owned->release();
      return unexpected(unexpected_exception_error());
    }
#endif
    if (!recorded) {
      owned->release();
      return fail(recorded);
    }
    recorded_sequence result;
    result.storage_ = std::move(owned);
    result.lifecycle_ = lifecycle::recorded;
    return result;
  }

private:
  auto require_retired() const noexcept -> void
  {
    assert(!storage_ && "recorded_sequence requires complete() or abandon() before destruction/assignment");
    if (storage_) { std::terminate(); }
  }
};

}// namespace vkexec
#endif
