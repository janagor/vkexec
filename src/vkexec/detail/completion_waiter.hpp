#ifndef VKEXEC_COMPLETION_WAITER_HPP
#define VKEXEC_COMPLETION_WAITER_HPP

#include <vkexec/detail/worker_callbacks.hpp>

#include <vulkan/vulkan_core.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <thread>

namespace vkexec::detail {

// One timeline and one completion worker per queue. The host agent publishes
// accepted jobs in signal order using list nodes constructed before submission.
class completion_waiter
{
public:
  explicit completion_waiter(VkDevice device);
  ~completion_waiter();

  completion_waiter(completion_waiter const &) = delete;
  auto operator=(completion_waiter const &) -> completion_waiter & = delete;
  completion_waiter(completion_waiter &&) = delete;
  auto operator=(completion_waiter &&) -> completion_waiter & = delete;

  struct job
  {
    std::uint64_t value_{};
    done_fn on_done_;
  };

  using pending_submission = std::list<job>;

  [[nodiscard]] auto timeline() const noexcept -> VkSemaphore { return timeline_; }
  [[nodiscard]] auto retired() const noexcept -> std::uint64_t { return retired_.load(std::memory_order_relaxed); }
  [[nodiscard]] auto lost() const noexcept -> bool { return lost_.load(std::memory_order_acquire); }
  auto mark_lost() noexcept -> void { lost_.store(true, std::memory_order_release); }

  auto arm(pending_submission &prepared, std::uint64_t value) noexcept -> void;
  auto shutdown() -> void;

private:
  auto run() -> void;
  auto wait_next() noexcept -> void;

  VkDevice device_;
  std::mutex mutex_;
  std::condition_variable cv_;
  // Construct both list sentinels before creating the Vulkan resource or starting the worker.
  pending_submission pending_;
  pending_submission active_;
  std::atomic<std::uint64_t> retired_;
  std::atomic<bool> lost_;
  bool shutting_down_{ false };
  VkSemaphore timeline_{ VK_NULL_HANDLE };
  std::thread thread_;
};

}// namespace vkexec::detail

#endif// VKEXEC_COMPLETION_WAITER_HPP
