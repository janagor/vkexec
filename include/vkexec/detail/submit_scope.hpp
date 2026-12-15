#ifndef VKEXEC_DETAIL_SUBMIT_SCOPE_HPP
#define VKEXEC_DETAIL_SUBMIT_SCOPE_HPP

//! \file
//! Internal command-buffer loan for one recording.

#include <vkexec/queue_context.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan.h>

#include <utility>

namespace vkexec::detail {

/**
 * Exclusive command-pool lease for one GPU submit.
 *
 * Exit (destructor or `release`) returns the lease. The pool remains leased
 * until the operation observes GPU completion.
 */
struct submit_scope
{
  queue_context *state_{ nullptr };
  VkCommandPool pool_{ VK_NULL_HANDLE };
  VkCommandBuffer cmd_{ VK_NULL_HANDLE };

  submit_scope() = default;
  submit_scope(submit_scope const &) = delete;
  auto operator=(submit_scope const &) -> submit_scope & = delete;

  submit_scope(submit_scope &&other) noexcept
    : state_(std::exchange(other.state_, nullptr)), pool_(other.pool_), cmd_(other.cmd_)
  {
    other.pool_ = VK_NULL_HANDLE;
    other.cmd_ = VK_NULL_HANDLE;
  }

  auto operator=(submit_scope &&other) noexcept -> submit_scope &
  {
    if (this == &other) { return *this; }
    release();
    state_ = std::exchange(other.state_, nullptr);
    pool_ = other.pool_;
    cmd_ = other.cmd_;
    other.pool_ = VK_NULL_HANDLE;
    other.cmd_ = VK_NULL_HANDLE;
    return *this;
  }

  ~submit_scope() { release(); }

  /**
   * Checks out a command pool for the context queue family, begins recording, and returns an open scope.
   *
   * @param host Context that owns the command pool.
   */
  [[nodiscard]] static auto open(queue_context &host) -> result<submit_scope>;

  //! Ends Vulkan recording on `cmd` (`vkEndCommandBuffer`).
  // NOLINTNEXTLINE(readability-make-member-function-const) -- ends Vulkan recording; not logically const
  [[nodiscard]] auto end_recording() -> status;

  //! Frees the command buffer and command-pool lease; safe to call more than once.
  //!
  //! Persistent synchronization failure during cleanup calls `std::terminate()`
  //! when GPU retirement cannot be established after the configured retries.
  auto release() noexcept -> void;
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_SUBMIT_SCOPE_HPP
