#ifndef VKEXEC_QUEUE_CONTEXT_HPP
#define VKEXEC_QUEUE_CONTEXT_HPP

//! \file
//! Execution infrastructure for one caller-owned Vulkan queue.

#include <mutex>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan.h>

#include <chrono>
#include <concepts>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>

namespace vkexec {

//! A queue and its command-buffer family, used by optional profiling.
struct queue_ref
{
  VkQueue queue_{ VK_NULL_HANDLE };
  std::uint32_t family_{ VK_QUEUE_FAMILY_IGNORED };
};

namespace detail {
  struct context_state;
  struct context_access;
  struct submit_scope;
}// namespace detail

/**
 * Owns command pools and execution workers for one borrowed Vulkan queue.
 *
 * The caller supplies a Vulkan 1.3 device with synchronization2 and timeline
 * semaphores enabled, an unprotected queue from that device, and its actual
 * queue family index. Scheduling and recording require a command-capable
 * queue. The queue must support the recorded commands.
 * Vulkan calls use the loader's ordinary device dispatch.
 *
 * Only one context may manage the same VkQueue at a time. Library queue calls
 * and caller queue calls made while holding lock_queue() share the same lock.
 *
 * Release all schedulers, senders and operation states before destruction.
 * Finish all submitted work and stop concurrent use, including direct queue
 * access. The context must outlive these uses and must not be destroyed from
 * a runtime worker callback. Its destructor joins the workers and releases
 * runtime resources. The caller keeps the Vulkan device and queue alive
 * through context destruction.
 */
class queue_context
{
  friend struct detail::context_access;
  friend struct detail::submit_scope;
  friend auto detail::post_host(queue_context *ctx, detail::host_task_fn task, std::chrono::milliseconds delay)
    -> status;
  friend auto detail::submit_recording(queue_context &ctx,
    VkCommandBuffer cmd,
    detail::submission_sync sync,
    detail::stop_fn stop,
    detail::done_fn done) -> result<bool>;

public:
  //! Throws std::invalid_argument for null handles or VK_QUEUE_FAMILY_IGNORED.
  //! Throws vkexec::error if Vulkan cannot create the completion semaphore.
  //! Host allocation and thread creation can also throw. In no-exception
  //! builds, these construction failures terminate.
  explicit queue_context(VkDevice device, VkQueue queue, std::uint32_t queue_family_index);
  ~queue_context();

  queue_context(queue_context const &) = delete;
  auto operator=(queue_context const &) -> queue_context & = delete;
  queue_context(queue_context &&) = delete;
  auto operator=(queue_context &&) -> queue_context & = delete;

  [[nodiscard]] auto get_scheduler() noexcept -> scheduler;
  [[nodiscard]] auto device() const noexcept -> VkDevice;
  [[nodiscard]] auto queue() const noexcept -> VkQueue;
  [[nodiscard]] auto queue_family() const noexcept -> std::uint32_t;

  //! Serialize direct Vulkan queue operations with library submissions. Release
  //! the guard before starting or waiting for work that needs the same queue.
  [[nodiscard]] auto lock_queue() const -> std::unique_lock<std::mutex>;

private:
  [[nodiscard]] auto acquire_command_pool() -> result<VkCommandPool>;
  auto release_command_pool(VkCommandPool pool) noexcept -> void;
  auto observe_result(VkResult result) noexcept -> void;
  [[nodiscard]] auto host_agent_thread_id() const noexcept -> std::thread::id;

  std::unique_ptr<detail::context_state> impl_;
};

namespace detail {
  struct context_access
  {
    [[nodiscard]] static auto queue_info(queue_context const &ctx) noexcept -> queue_ref
    { return { .queue_ = ctx.queue(), .family_ = ctx.queue_family() }; }

    [[nodiscard]] static auto host_agent_thread_id(queue_context const &ctx) noexcept -> std::thread::id
    { return ctx.host_agent_thread_id(); }

    [[nodiscard]] static auto device_lost(queue_context const &ctx) noexcept -> bool;
    static auto observe_result(queue_context &ctx, VkResult result) noexcept -> void { ctx.observe_result(result); }
  };
}// namespace detail
}// namespace vkexec

#endif// VKEXEC_QUEUE_CONTEXT_HPP
