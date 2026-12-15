#include "detail/completion_waiter.hpp"
#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"
#include <vkexec/config.hpp>

#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>

#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#if VKEXEC_HAS_EXCEPTIONS
#include <exception>
#endif
#include <list>
#include <mutex>
#include <optional>
#if VKEXEC_HAS_EXCEPTIONS
#include <new>
#endif
#include <utility>

namespace vkexec::detail {
namespace {

  constexpr std::size_t fence_poll_batch_size = 64;
  constexpr std::uint64_t poll_timeout_ns = 1'000'000ULL;// 1 ms; short so stop tokens stay responsive

}// namespace

completion_waiter::completion_waiter(VkDevice device) : device_(device), thread_([this]() noexcept -> void { run(); })
{}

completion_waiter::~completion_waiter() { shutdown(); }

auto completion_waiter::arm(pending_submission &prepared, VkFence fence) noexcept -> void
{
  prepared.front().fence_ = fence;
  {
    std::scoped_lock const lock(mutex_);
    // The operation retains the context through completion.
    pending_.splice(pending_.end(), prepared);
  }
  cv_.notify_one();
}

auto completion_waiter::shutdown() -> void
{
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return; }
    shutting_down_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) { thread_.join(); }
}

auto completion_waiter::finish_job(job item, std::optional<fence_error> failure) noexcept -> void
{
  // A polling error does not prove retirement. Keep the command buffer and
  // its fence alive until the real wait confirms retirement or device loss.
  VkResult const waited = wait_for_retirement(device_, 1, &item.fence_);
  vkDestroyFence(device_, item.fence_, nullptr);
  if (waited != VK_SUCCESS && !failure) { failure = make_vk_error_code(waited); }
  bool const stopped = item.stop_requested_ && item.stop_requested_();
  item.on_done_(std::move(failure), stopped);
}

auto completion_waiter::finish_all(std::list<job> &jobs, std::optional<fence_error> const &failure) noexcept -> void
{
  while (!jobs.empty()) {
    job item = std::move(jobs.front());
    jobs.pop_front();
    finish_job(std::move(item), failure);
  }
}

auto completion_waiter::wait_any_fence(std::list<job> const &jobs) -> std::optional<fence_error>
{
  // A bounded stack batch avoids allocations after submission. All jobs are
  // checked below, including fences beyond this batch, so none can starve.
  std::array<VkFence, fence_poll_batch_size> fences{};
  std::uint32_t count{};
  for (auto const &item : jobs) {
    fences.at(count++) = item.fence_;
    if (count == fences.size()) { break; }
  }
  VkResult const waited = dispatch_wait_for_fences(device_, count, fences.data(), VK_FALSE, poll_timeout_ns);
  if (waited == VK_SUCCESS || waited == VK_TIMEOUT) { return std::nullopt; }
  return make_vk_error_code(waited);
}

auto completion_waiter::reap_ready_jobs(std::list<job> &jobs) -> void
{
  for (auto it = jobs.begin(); it != jobs.end();) {
    VkResult const status = dispatch_get_fence_status(device_, it->fence_);
    if (status == VK_NOT_READY) {
      ++it;
      continue;
    }
    std::optional<fence_error> failure;
    if (status != VK_SUCCESS) { failure = make_vk_error_code(status); }
    job item = std::move(*it);
    it = jobs.erase(it);
    finish_job(std::move(item), std::move(failure));
  }
}

auto completion_waiter::run() -> void
{
  auto &active = active_;
  while (true) {
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this, &active]() -> bool { return shutting_down_ || !pending_.empty() || !active.empty(); });
      active.splice(active.end(), pending_);
      if (shutting_down_ && active.empty()) { return; }
    }
#if VKEXEC_HAS_EXCEPTIONS
    try {
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
      if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device_
                                                          && dispatch->fail_completion_poll_ != nullptr
                                                          && dispatch->fail_completion_poll_()) {
        throw std::bad_alloc{};
      }
#endif
#endif
      if (auto wait_error = wait_any_fence(active)) {
        finish_all(active, wait_error);
      } else {
        reap_ready_jobs(active);
      }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (std::bad_alloc const &) {
      // Defensive fallback for future worker additions: callbacks still follow
      // confirmed retirement, even when a fault is injected after arm().
      finish_all(active, std::current_exception());
    }
#endif
  }
}

}// namespace vkexec::detail
