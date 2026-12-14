#include "detail/host_agent.hpp"
#include <vkexec/config.hpp>

#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#if VKEXEC_HAS_EXCEPTIONS
#include <exception>
#endif
#include <latch>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace vkexec::detail {
namespace {

  // Identifies which host_agent is running on this thread (for nested enqueue).
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  thread_local host_agent *tls_current_agent{ nullptr };

  // Restores the previous TLS agent when leaving a task (supports nested enqueue).
  struct current_agent_guard
  {
    host_agent *previous_;

    explicit current_agent_guard(host_agent *agent) noexcept : previous_(tls_current_agent)
    { tls_current_agent = agent; }

    current_agent_guard(current_agent_guard const &) = delete;
    auto operator=(current_agent_guard const &) -> current_agent_guard & = delete;
    current_agent_guard(current_agent_guard &&) = delete;
    auto operator=(current_agent_guard &&) -> current_agent_guard & = delete;

    ~current_agent_guard() noexcept { tls_current_agent = previous_; }
  };

}// namespace

host_agent::host_agent()
{
  // Publish thread_id_ before the constructor returns so enqueue can detect the agent thread.
  std::latch ready{ 1 };
  thread_ = std::thread([this, &ready]() noexcept -> void {
    thread_id_ = std::this_thread::get_id();
    ready.count_down();
#if VKEXEC_HAS_EXCEPTIONS
    try {
      run();
    } catch (...) {
      std::terminate();
    }
#else
    run();
#endif
  });
  ready.wait();
}

host_agent::~host_agent() { shutdown(); }

auto host_agent::current() noexcept -> host_agent * { return tls_current_agent; }

auto host_agent::on_agent_thread() const noexcept -> bool { return std::this_thread::get_id() == thread_id_; }

auto host_agent::thread_id() const noexcept -> std::thread::id { return thread_id_; }

auto host_agent::enqueue(task_fn task) -> status
{
  // Inline execution avoids deadlock when a completion enqueues more work on the same agent.
  if (task && on_agent_thread()) {
    current_agent_guard const guard{ this };
    std::move(task)();
    return {};
  }
  return post(std::move(task));
}

auto host_agent::post(task_fn task) -> status
{
  if (!task) { return {}; }
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return fail(errc::invalid_argument, "host_agent enqueue after shutdown"); }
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
  current_agent_guard const guard{ this };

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
