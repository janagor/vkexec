#ifndef VKEXEC_QUEUE_CONTEXT_HPP
#define VKEXEC_QUEUE_CONTEXT_HPP

//! \file
//! Execution infrastructure for one caller-owned Vulkan queue.

#include <mutex>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan.h>

#include <concepts>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>

namespace vkexec {

namespace detail {
  struct context_state;
  struct context_access;
  struct submit_scope;
}// namespace detail

/**
 * Owns command pools and execution workers for one borrowed Vulkan queue.
 *
 * The caller supplies a Vulkan 1.3 device with synchronization2 and timeline
 * semaphores enabled, an unprotected command-capable queue from that device,
 * and its actual queue family index. The queue must support the recorded commands.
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
  friend auto detail::post_host(queue_context *ctx, detail::host_task_fn task) -> status;
  friend auto detail::submit_queue_marker(queue_context &ctx, detail::stop_fn stop, detail::done_fn done) -> status;

public:
  //! Throws std::invalid_argument for null handles or VK_QUEUE_FAMILY_IGNORED.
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

  //! Submit caller-owned command buffers and binary semaphores on this queue.
  //! The caller manages their retirement and synchronizes access to its fence.
  [[nodiscard]] auto submit(queue_submit const &info) const -> status;

private:
  [[nodiscard]] auto acquire_command_pool() -> result<VkCommandPool>;
  auto release_command_pool(VkCommandPool pool) noexcept -> void;
  [[nodiscard]] auto submit_and_wait(VkCommandBuffer cmd) const -> status;
  [[nodiscard]] auto submit_async(VkCommandBuffer cmd, VkSemaphore *out_semaphore, VkFence *out_fence) const -> status;

  [[nodiscard]] auto
    enqueue_fence_wait(VkSemaphore semaphore, VkFence fence, detail::stop_fn stop, detail::done_fn done) -> status;
  [[nodiscard]] auto prepare_borrowed_fence_wait(detail::stop_fn stop, detail::done_fn done)
    -> result<std::unique_ptr<detail::prepared_fence_wait>>;
  [[nodiscard]] auto enqueue_host(detail::host_task_fn task) -> status;
  [[nodiscard]] auto host_agent_thread_id() const noexcept -> std::thread::id;

  std::unique_ptr<detail::context_state> impl_;
};

namespace detail {
  struct context_access
  {
    [[nodiscard]] static auto queue_info(queue_context const &ctx) noexcept -> queue_ref
    { return { .queue_ = ctx.queue(), .family_ = ctx.queue_family() }; }

    [[nodiscard]] static auto submit_and_wait(queue_context &ctx, VkCommandBuffer cmd) -> status
    { return ctx.submit_and_wait(cmd); }

    [[nodiscard]] static auto
      submit_async(queue_context &ctx, VkCommandBuffer cmd, VkSemaphore *semaphore, VkFence *fence) -> status
    { return ctx.submit_async(cmd, semaphore, fence); }

    template<class StopToken, class Done>
      requires stdexec::stoppable_token<std::remove_cvref_t<StopToken>> && std::constructible_from<done_fn, Done &&>
    [[nodiscard]] static auto
      enqueue_fence_wait(queue_context &ctx, VkSemaphore semaphore, VkFence fence, StopToken token, Done &&done)
        -> status
    {
      stop_fn stop;
      if constexpr (!stdexec::unstoppable_token<std::remove_cvref_t<StopToken>>) {
        stop = [token = std::move(token)]() noexcept -> bool { return token.stop_requested(); };
      }
      return ctx.enqueue_fence_wait(semaphore, fence, std::move(stop), done_fn(std::forward<Done>(done)));
    }

    [[nodiscard]] static auto prepare_borrowed_fence_wait(queue_context &ctx, stop_fn stop, done_fn done)
      -> result<std::unique_ptr<prepared_fence_wait>>
    { return ctx.prepare_borrowed_fence_wait(std::move(stop), std::move(done)); }

    [[nodiscard]] static auto enqueue_host(queue_context &ctx, host_task_fn task) -> status
    { return ctx.enqueue_host(std::move(task)); }

    [[nodiscard]] static auto host_agent_thread_id(queue_context const &ctx) noexcept -> std::thread::id
    { return ctx.host_agent_thread_id(); }
  };
}// namespace detail
}// namespace vkexec

#endif// VKEXEC_QUEUE_CONTEXT_HPP
