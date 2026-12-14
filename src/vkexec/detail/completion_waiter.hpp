#ifndef VKEXEC_COMPLETION_WAITER_HPP
#define VKEXEC_COMPLETION_WAITER_HPP

#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan.h>

#include <condition_variable>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace vkexec::detail {

// Context-owned agent that waits on GPU fences and delivers sender completions.
// Multiple outstanding fences are polled together so overlapped submits stay concurrent.
class completion_waiter
{
public:
  using done_fn = vkexec::detail::done_fn;
  using stop_fn = vkexec::detail::stop_fn;

  completion_waiter(VkDevice device, VkQueue fallback_queue, std::shared_ptr<queue_synchronization_state> queue_state);
  ~completion_waiter();

  completion_waiter(completion_waiter const &) = delete;
  auto operator=(completion_waiter const &) -> completion_waiter & = delete;
  completion_waiter(completion_waiter &&) = delete;
  auto operator=(completion_waiter &&) -> completion_waiter & = delete;

  // Always waits for the GPU and destroys `semaphore`/`fence` before invoking `on_done`.
  auto enqueue(VkSemaphore semaphore, VkFence fence, stop_fn stop_requested, done_fn on_done) -> status;

  // Waits for a caller-owned fence; never destroys it (window per-frame fences).
  auto enqueue_borrowed(VkFence fence, stop_fn stop_requested, done_fn on_done) -> status;

  [[nodiscard]] auto prepare(stop_fn stop, done_fn done, bool destroy_fence)
    -> result<std::unique_ptr<prepared_fence_wait>>;

  // Drains outstanding waits and joins the agent thread. Safe to call more than once.
  auto shutdown() -> void;

  [[nodiscard]] auto on_agent_thread() const noexcept -> bool { return std::this_thread::get_id() == thread_.get_id(); }

private:
  struct job
  {
    VkSemaphore semaphore_{ VK_NULL_HANDLE };
    VkFence fence_{ VK_NULL_HANDLE };
    stop_fn stop_requested_;
    done_fn on_done_;
    bool stop_seen_{ false };
    // When false, wait for the fence but leave destruction to the caller.
    bool destroy_sync_{ true };
    std::optional<error> failure_;
  };

  struct prepared_job;

  auto run() -> void;
  auto finish_job(job item, std::optional<error> failure) noexcept -> void;
  auto finish_all(std::list<job> &jobs, std::optional<error> const &failure) -> void;
  [[nodiscard]] auto wait_any_fence(std::list<job> const &jobs) -> std::optional<error>;
  auto complete_without_fences(std::list<job> &jobs) -> void;
  auto reap_ready_jobs(std::list<job> &jobs) -> void;

  static auto poll_stop_flags(std::list<job> &jobs) noexcept -> void;

  VkDevice device_{ VK_NULL_HANDLE };
  // Used when a job has no fence (legacy path / reclaim without a fence).
  VkQueue fallback_queue_{ VK_NULL_HANDLE };
  std::shared_ptr<queue_synchronization_state> queue_state_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::list<job> pending_;
  // Construct both list sentinels before starting the thread (some libraries allocate them).
  std::list<job> active_;
  bool shutting_down_{ false };
  std::thread thread_;
};

}// namespace vkexec::detail

#endif// VKEXEC_COMPLETION_WAITER_HPP
