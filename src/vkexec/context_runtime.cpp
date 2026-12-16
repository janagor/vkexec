#include <vkexec/detail/submission_id.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <vkexec/config.hpp>
#if VKEXEC_HAS_EXCEPTIONS
#include <stdexcept>
#ifdef VKEXEC_TEST_VULKAN_DISPATCH
#include <new>
#endif
#else
#include <exception>
#endif
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>
#include <vulkan/vulkan_core.h>

#include "detail/completion_waiter.hpp"
#include "detail/context_state.hpp"
#include "detail/host_agent.hpp"
#include "detail/test_vulkan_dispatch.hpp"

namespace vkexec {

queue_context::queue_context(VkDevice device, VkQueue queue, std::uint32_t queue_family_index)
{
  if (device == VK_NULL_HANDLE || queue == VK_NULL_HANDLE || queue_family_index == VK_QUEUE_FAMILY_IGNORED) {
#if VKEXEC_HAS_EXCEPTIONS
    throw std::invalid_argument("queue_context requires a device, queue and queue family index");
#else
    std::terminate();
#endif
  }
  impl_ = std::make_unique<detail::context_state>(device, queue, queue_family_index);
}

queue_context::~queue_context() = default;

auto queue_context::get_scheduler() noexcept -> scheduler { return detail::scheduler_access::make(this); }
auto queue_context::device() const noexcept -> VkDevice { return impl_->device_; }
auto queue_context::queue() const noexcept -> VkQueue { return impl_->queue_; }
auto queue_context::queue_family() const noexcept -> std::uint32_t { return impl_->family_; }

detail::context_state::~context_state()
{
  // Finish worker callbacks before releasing any Vulkan objects they use.
  completion_waiter_.shutdown();
  host_agent_.shutdown();
  for (VkCommandPool pool : available_command_pools_) { vkDestroyCommandPool(device_, pool, nullptr); }
}

auto detail::allocate_submission_id() noexcept -> std::uint64_t
{
  static std::atomic<std::uint64_t> next_id{ 1 };
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

auto queue_context::lock_queue() const -> std::unique_lock<std::mutex>
{ return std::unique_lock{ impl_->queue_mutex_ }; }

auto queue_context::acquire_command_pool() -> result<VkCommandPool>
{
  if (impl_->completion_waiter_.lost()) { return fail(VK_ERROR_DEVICE_LOST); }
  {
    std::scoped_lock const lock(impl_->command_pools_mutex_);
    if (!impl_->available_command_pools_.empty()) {
      VkCommandPool pool = impl_->available_command_pools_.back();
      impl_->available_command_pools_.pop_back();
      return pool;
    }
  }
  VkCommandPoolCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  info.queueFamilyIndex = queue_family();
  info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool{ VK_NULL_HANDLE };
  if (VkResult const result = detail::dispatch_create_command_pool(device(), &info, &pool); result != VK_SUCCESS) {
    observe_result(result);
    return fail(result, "vkCreateCommandPool failed");
  }
  return pool;
}

auto queue_context::release_command_pool(VkCommandPool pool) noexcept -> void
{
  if (pool == VK_NULL_HANDLE) { return; }
  auto const reset = impl_->completion_waiter_.lost() ? VK_ERROR_DEVICE_LOST : vkResetCommandPool(device(), pool, 0);
  if (reset != VK_SUCCESS) {
    observe_result(reset);
    vkDestroyCommandPool(device(), pool, nullptr);
    return;
  }
#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    std::scoped_lock const lock(impl_->command_pools_mutex_);
    impl_->available_command_pools_.push_back(pool);
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    vkDestroyCommandPool(device(), pool, nullptr);
  }
#endif
}

auto queue_context::host_agent_thread_id() const noexcept -> std::thread::id { return impl_->host_agent_.thread_id(); }

auto queue_context::observe_result(VkResult result) noexcept -> void
{
  if (result == VK_ERROR_DEVICE_LOST) { impl_->completion_waiter_.mark_lost(); }
}

auto detail::context_access::device_lost(queue_context const &ctx) noexcept -> bool
{ return ctx.impl_->completion_waiter_.lost(); }

auto detail::post_host(queue_context *ctx, host_task_fn task, std::chrono::milliseconds delay) -> status
{
  if (ctx == nullptr) { return fail(std::errc::invalid_argument, "scheduler has no queue context"); }
  return ctx->impl_->host_agent_.post(std::move(task), delay);
}

auto detail::submit_recording(queue_context &ctx, VkCommandBuffer cmd, submission_sync sync, stop_fn stop, done_fn done)
  -> result<bool>
{
  auto &state = *ctx.impl_;
  auto &waiter = state.completion_waiter_;
  if (!std::in_range<std::uint32_t>(sync.waits_.size()) || !std::in_range<std::uint32_t>(sync.signals_.size())) {
    return fail(std::errc::value_too_large, "too many semaphore operations for one Vulkan submission");
  }
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  if (auto dispatch = current_test_vulkan_dispatch();
    dispatch && dispatch->device_ == ctx.device() && dispatch->fail_enqueue_ != nullptr && dispatch->fail_enqueue_()) {
    throw std::bad_alloc{};
  }
#endif
  completion_waiter::pending_submission prepared;
  prepared.push_back(completion_waiter::job{ .on_done_ = std::move(done) });
  VkCommandBufferSubmitInfo const command{
    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .pNext = nullptr, .commandBuffer = cmd, .deviceMask = 1
  };
  VkSemaphoreSubmitInfo completion{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
    .pNext = nullptr,
    .semaphore = waiter.timeline(),
    .value = 0,
    .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    .deviceIndex = 0 };
  std::array<VkSubmitInfo2, 2> submissions{};
  auto &recording = submissions.front();
  recording.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  recording.waitSemaphoreInfoCount = static_cast<std::uint32_t>(sync.waits_.size());
  recording.pWaitSemaphoreInfos = sync.waits_.data();
  recording.commandBufferInfoCount = cmd == VK_NULL_HANDLE ? 0U : 1U;
  recording.pCommandBufferInfos = cmd == VK_NULL_HANDLE ? nullptr : &command;
  recording.signalSemaphoreInfoCount = static_cast<std::uint32_t>(sync.signals_.size());
  recording.pSignalSemaphoreInfos = sync.signals_.data();

  // Signal operations in one batch are unordered. A following batch in the
  // same queue call lets the host observe retirement of external signals too.
  std::uint32_t const batch_count = sync.signals_.empty() ? 1U : 2U;
  auto &retirement = submissions.at(batch_count - 1);
  retirement.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  retirement.signalSemaphoreInfoCount = 1;
  retirement.pSignalSemaphoreInfos = &completion;
  {
    auto const guard = ctx.lock_queue();
    if (waiter.lost()) { return fail(error{ .code_ = make_vk_error_code(VK_ERROR_DEVICE_LOST), .detail_ = {} }); }
    // The limit is at least INT32_MAX on every Vulkan timeline-capable device.
    // Bound the outstanding distance without needing the physical device.
    constexpr auto max_value_difference = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    if (state.last_submission_ == std::numeric_limits<std::uint64_t>::max()
        || state.last_submission_ - waiter.retired() >= max_value_difference) {
      return fail(std::errc::value_too_large, "queue completion timeline value is out of range");
    }
    completion.value = state.last_submission_ + 1;
    // This final check under the queue lock is the submission decision.
    if (stop && stop()) { return false; }
    VkResult const submitted = dispatch_queue_submit2(ctx.queue(), batch_count, submissions.data(), VK_NULL_HANDLE);
    if (submitted != VK_SUCCESS && submitted != VK_ERROR_DEVICE_LOST) {
      return fail(error{ .code_ = make_vk_error_code(submitted), .detail_ = {} });
    }
    // Loss can leave the submission's resources in use. The worker retires
    // this job through the same wait path and reports loss instead of success.
    ctx.observe_result(submitted);
    state.last_submission_ = completion.value;
  }
  // Only the host agent submits. It publishes these nodes in the same order,
  // and a GPU signal that happened during vkQueueSubmit2 remains observable.
  waiter.arm(prepared, completion.value);
  return true;
}

}// namespace vkexec
