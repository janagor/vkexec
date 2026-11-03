#include "detail/completion_waiter.hpp"
#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"
#include <vkexec/config.hpp>

#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
#include <new>
#endif
#include <utility>
#include <vector>

namespace vkexec::detail {
namespace {

  constexpr std::uint64_t poll_timeout_ns = 1'000'000ULL;// 1 ms; short so stop tokens stay responsive

  // Always wait for the GPU (or queue idle), then destroy owned semaphore/fence.
  [[nodiscard]] auto reclaim_sync(VkDevice device,
    VkQueue fallback_queue,
    queue_synchronization_state &queue_state,
    VkSemaphore semaphore,
    VkFence fence) noexcept -> VkResult
  {
    VkResult waited = VK_SUCCESS;
    if (fence != VK_NULL_HANDLE) {
      waited = wait_for_retirement(device, 1, &fence);
      // Without confirmed retirement, completing the sender would release its command buffer.
    } else if (fallback_queue != VK_NULL_HANDLE) {
      auto const guard = queue_state.lock();
      waited = wait_for_queue_retirement(fallback_queue);
    } else if (semaphore != VK_NULL_HANDLE) {
      std::terminate();
    }
    if (semaphore != VK_NULL_HANDLE) { vkDestroySemaphore(device, semaphore, nullptr); }
    if (fence != VK_NULL_HANDLE) { vkDestroyFence(device, fence, nullptr); }
    return waited;
  }

}// namespace

completion_waiter::completion_waiter(VkDevice device,
  VkQueue fallback_queue,
  std::shared_ptr<queue_synchronization_state> queue_state)
  : device_(device), fallback_queue_(fallback_queue), queue_state_(std::move(queue_state)),
    thread_([this]() noexcept -> void {
#if VKEXEC_HAS_EXCEPTIONS
      try {
        run();
      } catch (...) {
        std::terminate();
      }
#else
      run();
#endif
    })
{}

completion_waiter::~completion_waiter() { shutdown(); }

auto completion_waiter::enqueue(VkSemaphore semaphore, VkFence fence, stop_fn stop_requested, done_fn on_done) -> status
{
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  if (auto dispatch = current_test_vulkan_dispatch();
    dispatch && dispatch->device_ == device_ && dispatch->fail_enqueue_ && dispatch->fail_enqueue_()) {
    throw std::bad_alloc{};
  }
#endif
  std::unique_lock lock(mutex_);
  if (!shutting_down_) {
    pending_.reserve(pending_.size() + 1);
    pending_.push_back(job{
      .semaphore_ = semaphore,
      .fence_ = fence,
      .stop_requested_ = std::move(stop_requested),
      .on_done_ = std::move(on_done),
      .stop_seen_ = false,
      .destroy_sync_ = true,
    });
    lock.unlock();
    cv_.notify_one();
    return {};
  }
  lock.unlock();

  // No waiter mutex is held while reclaiming or completing synchronously.
  error failure = make_error(errc::invalid_argument, "completion_waiter enqueue after shutdown");
  status result = fail(failure);
  (void)reclaim_sync(device_, fallback_queue_, *queue_state_, semaphore, fence);
  if (on_done) { on_done(std::move(failure), false); }
  return result;
}

auto completion_waiter::enqueue_borrowed(VkFence fence, stop_fn stop_requested, done_fn on_done) -> status
{
  std::unique_lock lock(mutex_);
  if (!shutting_down_) {
    pending_.reserve(pending_.size() + 1);
    pending_.push_back(job{
      .semaphore_ = VK_NULL_HANDLE,
      .fence_ = fence,
      .stop_requested_ = std::move(stop_requested),
      .on_done_ = std::move(on_done),
      .stop_seen_ = false,
      .destroy_sync_ = false,
    });
    lock.unlock();
    cv_.notify_one();
    return {};
  }
  lock.unlock();

  error failure = make_error(errc::invalid_argument, "completion_waiter enqueue after shutdown");
  status result = fail(failure);
  if (on_done) { on_done(std::move(failure), false); }
  return result;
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

auto completion_waiter::finish_job(job item, std::optional<error> failure) noexcept -> void
{
  // Reclaim (or wait) before the callback so senders can free command buffers safely.
  if (item.destroy_sync_) {
    VkResult const waited = reclaim_sync(device_, fallback_queue_, *queue_state_, item.semaphore_, item.fence_);
    if (waited != VK_SUCCESS && !failure) { failure = error{ .code_ = make_vk_error_code(waited), .detail_ = {} }; }
  } else if (item.fence_ != VK_NULL_HANDLE) {
    VkResult const waited = wait_for_retirement(device_, 1, &item.fence_);
    if (waited != VK_SUCCESS && !failure) { failure = error{ .code_ = make_vk_error_code(waited), .detail_ = {} }; }
  }
  if (item.on_done_) { item.on_done_(std::move(failure), item.stop_seen_); }
}

auto completion_waiter::finish_all(std::vector<job> &jobs, std::optional<error> const &failure) -> void
{
  for (job &item : jobs) { finish_job(std::move(item), failure); }
  jobs.clear();
}

auto completion_waiter::poll_stop_flags(std::vector<job> &jobs) noexcept -> void
{
  for (job &item : jobs) {
    if (item.stop_requested_) { item.stop_seen_ = item.stop_seen_ || item.stop_requested_(); }
  }
}

auto completion_waiter::collect_fences(std::vector<job> const &jobs, std::vector<VkFence> &fences) -> void
{
  fences.clear();
  fences.reserve(jobs.size());
  for (job const &item : jobs) {
    if (item.fence_ != VK_NULL_HANDLE) { fences.push_back(item.fence_); }
  }
}

auto completion_waiter::wait_any_fence(std::vector<VkFence> const &fences) -> std::optional<error>
{
  if (fences.empty()) { return std::nullopt; }
  // VK_FALSE: wake when any fence signals so overlapping submits complete independently.
  VkResult const wait_result = dispatch_wait_for_fences(
    device_, static_cast<std::uint32_t>(fences.size()), fences.data(), VK_FALSE, poll_timeout_ns);
  if (wait_result == VK_SUCCESS || wait_result == VK_TIMEOUT) { return std::nullopt; }
  return make_vk_error(wait_result, "vkWaitForFences failed");
}

auto completion_waiter::complete_without_fences(std::vector<job> &jobs) -> void
{
  // Jobs without fences fall back to queue idle (should be rare after submit_async).
  VkResult const result = [&]() -> VkResult {
    auto const guard = queue_state_->lock();
    return dispatch_queue_wait_idle(fallback_queue_);
  }();
  if (result != VK_SUCCESS) {
    finish_all(jobs, make_vk_error(result, "vkQueueWaitIdle failed"));
    return;
  }
  finish_all(jobs, std::nullopt);
}

auto completion_waiter::reap_ready_jobs(std::vector<job> &jobs) -> void
{
  std::vector<job> still_waiting;
  still_waiting.reserve(jobs.size());

  for (job &item : jobs) {
    if (item.fence_ == VK_NULL_HANDLE) {
      finish_job(std::move(item), std::nullopt);
      continue;
    }

    VkResult const status = dispatch_get_fence_status(device_, item.fence_);
    if (status == VK_SUCCESS) {
      finish_job(std::move(item), std::nullopt);
      continue;
    }
    if (status == VK_NOT_READY) {
      still_waiting.push_back(std::move(item));
      continue;
    }
    finish_job(std::move(item), make_vk_error(status, "vkGetFenceStatus failed"));
  }

  jobs = std::move(still_waiting);
}

auto completion_waiter::run() -> void
{
  std::vector<job> active;
  std::vector<VkFence> fences;

  while (true) {
    {
      std::unique_lock lock(mutex_);
      // Stay awake while work is active so we can keep polling fences and stop tokens.
      cv_.wait(lock, [this, &active]() -> bool { return shutting_down_ || !pending_.empty() || !active.empty(); });
      if (!pending_.empty()) {
        active.insert(active.end(), std::make_move_iterator(pending_.begin()), std::make_move_iterator(pending_.end()));
        pending_.clear();
      }
      if (shutting_down_ && active.empty()) { return; }
    }

    poll_stop_flags(active);
    collect_fences(active, fences);

    if (fences.empty()) {
      if (!active.empty()) { complete_without_fences(active); }
      continue;
    }

    if (std::optional<error> const wait_error = wait_any_fence(fences)) {
      finish_all(active, wait_error);
      continue;
    }

    reap_ready_jobs(active);
  }
}

}// namespace vkexec::detail
