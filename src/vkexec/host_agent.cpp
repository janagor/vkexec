#include "detail/host_agent.hpp"

#include <vkexec/detail/result.hpp>

#include <chrono>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace vkexec::detail {
host_agent::host_agent() : thread_([this]() noexcept -> void { run(); }), thread_id_(thread_.get_id()) {}

host_agent::~host_agent() { shutdown(); }

auto host_agent::thread_id() const noexcept -> std::thread::id { return thread_id_; }

auto host_agent::post(task_fn task, std::chrono::milliseconds delay) -> status
{
  if (!task) { return {}; }
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return fail(std::errc::invalid_argument, "host_agent enqueue after shutdown"); }
    if (delay == std::chrono::milliseconds::zero()) {
      pending_.push_back(std::move(task));
    } else {
      delayed_.emplace(clock::now() + delay, std::move(task));
    }
  }
  cv_.notify_one();
  return {};
}

auto host_agent::shutdown() -> void
{
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return; }
    shutting_down_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) { thread_.join(); }
}

auto host_agent::run() -> void
{
  // Swap under the lock, then run outside so enqueued work can proceed without contention.
  std::vector<task_fn> local;
  for (;;) {
    task_fn due;
    {
      std::unique_lock lock(mutex_);
      while (pending_.empty() && !shutting_down_) {
        if (delayed_.empty()) {
          cv_.wait(lock);
        } else if (auto const deadline = delayed_.begin()->first; deadline > clock::now()) {
          cv_.wait_until(lock, deadline);
        } else {
          break;
        }
      }
      if (shutting_down_ && pending_.empty() && delayed_.empty()) { return; }
      // Service at most one timed task before each batch of immediate work.
      // Shutdown wakes the worker and flushes timed tasks without waiting.
      if (!delayed_.empty() && (shutting_down_ || delayed_.begin()->first <= clock::now())) {
        due = std::move(delayed_.begin()->second);
        delayed_.erase(delayed_.begin());
      }
      local.swap(pending_);
    }
    if (due) { std::move(due)(); }
    for (task_fn &task : local) {
      if (task) { std::move(task)(); }
    }
    local.clear();
  }
}

}// namespace vkexec::detail
