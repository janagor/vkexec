#include "detail/host_agent.hpp"

#include <vkexec/result.hpp>

#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace vkexec::detail {
host_agent::host_agent() : thread_([this]() noexcept -> void { run(); }), thread_id_(thread_.get_id()) {}

host_agent::~host_agent() { shutdown(); }

auto host_agent::thread_id() const noexcept -> std::thread::id { return thread_id_; }

auto host_agent::post(task_fn task) -> status
{
  if (!task) { return {}; }
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return fail(std::errc::invalid_argument, "host_agent enqueue after shutdown"); }
    pending_.push_back(std::move(task));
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
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this]() -> bool { return shutting_down_ || !pending_.empty(); });
      if (shutting_down_ && pending_.empty()) { return; }
      local.swap(pending_);
    }
    for (task_fn &task : local) {
      if (task) { std::move(task)(); }
    }
    local.clear();
  }
}

}// namespace vkexec::detail
