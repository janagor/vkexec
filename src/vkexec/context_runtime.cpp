#include <vkexec/detail/submission_id.hpp>

#include <atomic>
#include <cstdint>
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
#include <vkexec/detail/submission.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>
#include <vulkan/vulkan_core.h>

#include "detail/completion_waiter.hpp"
#include "detail/context_state.hpp"
#include "detail/host_agent.hpp"
#include "detail/retirement_wait.hpp"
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
    return fail(result, "vkCreateCommandPool failed");
  }
  return pool;
}

auto queue_context::release_command_pool(VkCommandPool pool) noexcept -> void
{
  if (pool == VK_NULL_HANDLE) { return; }
  if (vkResetCommandPool(device(), pool, 0) != VK_SUCCESS) {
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

auto detail::post_host(queue_context *ctx, host_task_fn task) -> status
{
  if (ctx == nullptr) { return fail(std::errc::invalid_argument, "scheduler has no queue context"); }
  return ctx->impl_->host_agent_.post(std::move(task));
}

auto detail::submit_fenced(queue_context &ctx, VkCommandBuffer cmd, stop_fn stop, done_fn done) -> status
{
  auto &waiter = ctx.impl_->completion_waiter_;
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  if (auto dispatch = current_test_vulkan_dispatch();
    dispatch && dispatch->device_ == ctx.device() && dispatch->fail_enqueue_ != nullptr && dispatch->fail_enqueue_()) {
    throw std::bad_alloc{};
  }
#endif
  completion_waiter::pending_submission prepared;
  prepared.push_back(completion_waiter::job{ .stop_requested_ = std::move(stop), .on_done_ = std::move(done) });
  VkFence fence{ VK_NULL_HANDLE };
  VkResult submitted{};
  {
    auto const guard = ctx.lock_queue();
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (auto created = vkCreateFence(ctx.device(), &info, nullptr, &fence); created != VK_SUCCESS) {
      return fail(created, "vkCreateFence failed");
    }

    VkSubmitInfo submission{};
    submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submission.commandBufferCount = 1;
    submission.pCommandBuffers = &cmd;
    bool const marker = cmd == VK_NULL_HANDLE;
    submitted = dispatch_queue_submit(ctx.queue(), marker ? 0U : 1U, marker ? nullptr : &submission, fence);
  }
  if (submitted == VK_ERROR_DEVICE_LOST) {
    // Vulkan treats loss as an accepted submission for resource lifetime.
    // Wait on the host agent outside the queue lock before reclaiming anything.
    (void)wait_for_retirement(ctx.device(), 1, &fence, dispatch_wait_for_fences);
  }
  if (submitted != VK_SUCCESS) {
    vkDestroyFence(ctx.device(), fence, nullptr);
    return fail(error{ .code_ = make_vk_error_code(submitted), .detail_ = {} });
  }
  // Arming cannot fail or allocate after a successful submit.
  waiter.arm(prepared, fence);
  return {};
}

auto queue_context::submit(queue_submit const &info) const -> status
{ return detail::submit(info, queue(), impl_->queue_mutex_); }

}// namespace vkexec
