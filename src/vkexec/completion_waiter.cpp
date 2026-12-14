#include "detail/completion_waiter.hpp"
#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"
#include <vkexec/config.hpp>

#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <list>
#include <memory>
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
    // Allocate before transferring ownership of callbacks or Vulkan objects.
    pending_.emplace_back();
    pending_.back() = job{
      .semaphore_ = semaphore,
      .fence_ = fence,
      .stop_requested_ = std::move(stop_requested),
      .on_done_ = std::move(on_done),
      .stop_seen_ = false,
      .destroy_sync_ = true,
      .failure_ = {},
    };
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
    // Allocate before transferring ownership of callbacks or Vulkan objects.
    pending_.emplace_back();
    pending_.back() = job{
      .semaphore_ = VK_NULL_HANDLE,
      .fence_ = fence,
      .stop_requested_ = std::move(stop_requested),
      .on_done_ = std::move(on_done),
      .stop_seen_ = false,
      .destroy_sync_ = false,
      .failure_ = {},
    };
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

struct completion_waiter::prepared_job final : prepared_fence_wait
{
  completion_waiter *owner_;
  std::list<job> reserved_;

  prepared_job(completion_waiter &owner, stop_fn stop, done_fn done, bool destroy_fence) : owner_(&owner)
  {
    reserved_.push_back(job{ .stop_requested_ = std::move(stop),
      .on_done_ = std::move(done),
      .destroy_sync_ = destroy_fence,
      .failure_ = {} });
  }

  auto arm(VkFence fence, std::optional<error> failure) noexcept -> void override
  {
    reserved_.front().fence_ = fence;
    reserved_.front().failure_ = std::move(failure);
    {
      std::scoped_lock const lock(owner_->mutex_);
      // The caller retains the context through completion, so shutdown cannot race arm.
      owner_->pending_.splice(owner_->pending_.end(), reserved_);
    }
    owner_->cv_.notify_one();
  }
};

auto completion_waiter::prepare(stop_fn stop, done_fn done, bool destroy_fence)
  -> result<std::unique_ptr<prepared_fence_wait>>
{
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  if (auto dispatch = current_test_vulkan_dispatch();
    dispatch && dispatch->device_ == device_ && dispatch->fail_enqueue_ && dispatch->fail_enqueue_()) {
    throw std::bad_alloc{};
  }
#endif
  std::scoped_lock const lock(mutex_);
  if (shutting_down_) { return fail(errc::invalid_argument, "completion_waiter prepare after shutdown"); }
  return std::unique_ptr<prepared_fence_wait>{ new prepared_job(
    *this, std::move(stop), std::move(done), destroy_fence) };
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
  if (item.failure_) { failure = std::move(item.failure_); }
  // Reclaim (or wait) before the callback so senders can free command buffers safely.
  if (item.destroy_sync_) {
    VkResult const waited = reclaim_sync(device_, fallback_queue_, *queue_state_, item.semaphore_, item.fence_);
    if (waited != VK_SUCCESS && !failure) { failure = error{ .code_ = make_vk_error_code(waited), .detail_ = {} }; }
  } else if (item.fence_ != VK_NULL_HANDLE) {
    VkResult const waited = wait_for_retirement(device_, 1, &item.fence_);
    if (waited != VK_SUCCESS && !failure) { failure = error{ .code_ = make_vk_error_code(waited), .detail_ = {} }; }
  }
  if (item.stop_requested_) { item.stop_seen_ = item.stop_seen_ || item.stop_requested_(); }
  if (item.on_done_) { item.on_done_(std::move(failure), item.stop_seen_); }
}

auto completion_waiter::finish_all(std::list<job> &jobs, std::optional<error> const &failure) -> void
{
  while (!jobs.empty()) {
    job item = std::move(jobs.front());
    jobs.pop_front();
    if (item.stop_requested_) { item.stop_seen_ = item.stop_seen_ || item.stop_requested_(); }
    // Worker-generated errors carry codes only, so propagating a failure cannot allocate.
    std::optional<error> code;
    if (failure) { code = error{ .code_ = failure->code_, .detail_ = {} }; }
    finish_job(std::move(item), std::move(code));
  }
}

auto completion_waiter::poll_stop_flags(std::list<job> &jobs) noexcept -> void
{
  for (job &item : jobs) {
    if (item.stop_requested_) { item.stop_seen_ = item.stop_seen_ || item.stop_requested_(); }
  }
}

auto completion_waiter::wait_any_fence(std::list<job> const &jobs) -> std::optional<error>
{
  // A bounded stack batch avoids allocations after submission. All jobs are
  // checked below, including fences beyond this batch, so none can starve.
  std::array<VkFence, fence_poll_batch_size> fences{};
  std::uint32_t count{};
  for (auto const &item : jobs) {
    if (item.fence_ != VK_NULL_HANDLE) {
      fences.at(count++) = item.fence_;
      if (count == fences.size()) { break; }
    }
  }
  if (count == 0) { return std::nullopt; }
  VkResult const waited = dispatch_wait_for_fences(device_, count, fences.data(), VK_FALSE, poll_timeout_ns);
  if (waited == VK_SUCCESS || waited == VK_TIMEOUT) { return std::nullopt; }
  return error{ .code_ = make_vk_error_code(waited), .detail_ = {} };
}

auto completion_waiter::complete_without_fences(std::list<job> &jobs) -> void
{
  VkResult const result = [&]() -> VkResult {
    auto const guard = queue_state_->lock();
    return dispatch_queue_wait_idle(fallback_queue_);
  }();
  if (result != VK_SUCCESS) {
    finish_all(jobs, error{ .code_ = make_vk_error_code(result), .detail_ = {} });
    return;
  }
  finish_all(jobs, std::nullopt);
}

auto completion_waiter::reap_ready_jobs(std::list<job> &jobs) -> void
{
  for (auto it = jobs.begin(); it != jobs.end();) {
    VkResult const status = it->fence_ == VK_NULL_HANDLE ? VK_SUCCESS : dispatch_get_fence_status(device_, it->fence_);
    if (status == VK_NOT_READY) {
      ++it;
      continue;
    }
    std::optional<error> failure;
    if (status != VK_SUCCESS) { failure = error{ .code_ = make_vk_error_code(status), .detail_ = {} }; }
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
                                                          && dispatch->fail_completion_poll_
                                                          && dispatch->fail_completion_poll_()) {
        throw std::bad_alloc{};
      }
#endif
#endif
      poll_stop_flags(active);
      bool const has_fences =
        std::ranges::any_of(active, [](job const &item) noexcept -> bool { return item.fence_ != VK_NULL_HANDLE; });
      if (!has_fences) {
        complete_without_fences(active);
      } else if (auto wait_error = wait_any_fence(active)) {
        finish_all(active, wait_error);
      } else {
        reap_ready_jobs(active);
      }
#if VKEXEC_HAS_EXCEPTIONS
    } catch (std::bad_alloc const &) {
      // Defensive fallback for future worker additions: callbacks still follow
      // confirmed retirement, even when a fault is injected after arm().
      finish_all(active, unexpected_exception_error());
    }
#endif
  }
}

}// namespace vkexec::detail
