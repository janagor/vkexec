#ifndef VKEXEC_HOST_AGENT_HPP
#define VKEXEC_HOST_AGENT_HPP

#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace vkexec::detail {

// Context-owned host run queue for Vulkan submission and value completions.
class host_agent
{
public:
  using task_fn = host_task_fn;

  host_agent();
  ~host_agent();

  host_agent(host_agent const &) = delete;
  auto operator=(host_agent const &) -> host_agent & = delete;
  host_agent(host_agent &&) = delete;
  auto operator=(host_agent &&) -> host_agent & = delete;

  // Runs `task` on the agent thread. Runs inline when already on that thread to
  // avoid self-deadlock if a completion enqueues more work.
  auto enqueue(task_fn task) -> status;

  // Always defer the task, including when a task is already running on the agent.
  auto post(task_fn task) -> status;

  // Drains remaining tasks and joins the agent thread. Safe to call more than once.
  auto shutdown() -> void;

  [[nodiscard]] auto on_agent_thread() const noexcept -> bool;
  [[nodiscard]] auto thread_id() const noexcept -> std::thread::id;

  // Agent currently executing a task on this thread, or null.
  [[nodiscard]] static auto current() noexcept -> host_agent *;

private:
  auto run() -> void;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<task_fn> pending_;
  bool shutting_down_{ false };
  std::thread::id thread_id_;
  std::thread thread_;
};

}// namespace vkexec::detail

#endif// VKEXEC_HOST_AGENT_HPP
