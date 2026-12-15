#ifndef VKEXEC_COMPLETION_WAITER_HPP
#define VKEXEC_COMPLETION_WAITER_HPP

#include <vkexec/detail/worker_callbacks.hpp>

#include <vulkan/vulkan.h>

#include <condition_variable>
#include <list>
#include <mutex>
#include <optional>
#include <thread>

namespace vkexec::detail {

// Context-owned agent that waits on GPU fences and delivers sender completions.
// Multiple outstanding fences are polled together so overlapped submits stay concurrent.
class completion_waiter
{
public:
  using done_fn = vkexec::detail::done_fn;
  using stop_fn = vkexec::detail::stop_fn;

  explicit completion_waiter(VkDevice device);
  ~completion_waiter();

  completion_waiter(completion_waiter const &) = delete;
  auto operator=(completion_waiter const &) -> completion_waiter & = delete;
  completion_waiter(completion_waiter &&) = delete;
  auto operator=(completion_waiter &&) -> completion_waiter & = delete;

  // Construct all throwing bookkeeping before queue submission, then splice
  // the submitted fence into the worker's pending list without allocating.
  struct job
  {
    VkFence fence_{ VK_NULL_HANDLE };
    stop_fn stop_requested_;
    done_fn on_done_;
  };

  using pending_submission = std::list<job>;

  auto arm(pending_submission &prepared, VkFence fence) noexcept -> void;

  // Drains outstanding waits and joins the agent thread. Safe to call more than once.
  auto shutdown() -> void;

private:
  auto run() -> void;
  auto finish_job(job item, std::optional<fence_error> failure) noexcept -> void;
  auto finish_all(std::list<job> &jobs, std::optional<fence_error> const &failure) noexcept -> void;
  [[nodiscard]] auto wait_any_fence(std::list<job> const &jobs) -> std::optional<fence_error>;
  auto reap_ready_jobs(std::list<job> &jobs) -> void;

  VkDevice device_;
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
