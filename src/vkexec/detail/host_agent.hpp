#ifndef VKEXEC_HOST_AGENT_HPP
#define VKEXEC_HOST_AGENT_HPP

#include <vkexec/detail/result.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>

#include <chrono>
#include <condition_variable>
#include <map>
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

  // Always defer the task, including when a task is already running on the agent.
  auto post(task_fn task, std::chrono::milliseconds delay) -> status;

  // Drains remaining tasks and joins the agent thread. Safe to call more than once.
  auto shutdown() -> void;

  [[nodiscard]] auto thread_id() const noexcept -> std::thread::id;

private:
  using clock = std::chrono::steady_clock;
  auto run() -> void;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<task_fn> pending_;
  std::multimap<clock::time_point, task_fn> delayed_;
  bool shutting_down_{ false };
  std::thread thread_;
  std::thread::id thread_id_;
};

}// namespace vkexec::detail

#endif// VKEXEC_HOST_AGENT_HPP
