#ifndef VKEXEC_RECORDED_SEQUENCE_HPP
#define VKEXEC_RECORDED_SEQUENCE_HPP

#include <vkexec/detail/pass_execution.hpp>

#include <cstdint>

namespace vkexec {

struct record_into_options;

//! Owns recording resources until explicit retirement. Does not own Vulkan commands.
class recorded_sequence
{
  struct storage
  {
    detail::context_handle state_;
    explicit storage(detail::context_handle state) : state_(std::move(state)) {}
    storage(storage const &) = delete;
    auto operator=(storage const &) -> storage & = delete;
    storage(storage &&) = delete;
    auto operator=(storage &&) -> storage & = delete;
    virtual ~storage() = default;
    virtual auto finish() -> status = 0;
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
      if (!completed) { return completed; }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      return unexpected(unexpected_exception_error());
    }
#endif
    return {};
  }

  //! Precondition: caller discarded/reset the command buffer without submitting it.
  [[nodiscard]] auto abandon() -> status
  {
    if (lifecycle_ != lifecycle::recorded) {
      return fail(errc::invalid_argument, "abandon requires an unsubmitted recording");
    }
    storage_.reset();
    lifecycle_ = lifecycle::retired;
    return {};
  }

private:
  template<class Graph>
  friend auto record_into(context &ctx, VkCommandBuffer cmd, Graph &&expression, record_into_options options)
    -> result<recorded_sequence>;

  template<class Steps>
  [[nodiscard]] static auto record(context &ctx, VkCommandBuffer cmd, queue_ref queue, Steps steps)
    -> result<recorded_sequence>
  {
    auto owned = std::make_unique<model<Steps>>(detail::context_access::state(ctx), std::move(steps));
    status recorded;
#if VKEXEC_HAS_EXCEPTIONS
    try {
#endif
      recorded = detail::record_external(ctx, cmd, queue, owned->steps_);
#if VKEXEC_HAS_EXCEPTIONS
    } catch (...) {
      return unexpected(unexpected_exception_error());
    }
#endif
    if (!recorded) { return fail(recorded); }
    recorded_sequence result;
    result.storage_ = std::move(owned);
    result.lifecycle_ = lifecycle::recorded;
    return result;
  }

  auto require_retired() const noexcept -> void
  {
    assert(!storage_ && "recorded_sequence requires complete() or abandon() before destruction/assignment");
    if (storage_) { std::terminate(); }
  }
};

}// namespace vkexec
#endif
