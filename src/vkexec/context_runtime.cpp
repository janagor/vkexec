#include <vkexec/detail/submission_id.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <vkexec/config.hpp>
#if !VKEXEC_HAS_EXCEPTIONS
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

auto queue_context::enqueue_fence_wait(VkSemaphore semaphore, VkFence fence, detail::stop_fn stop, detail::done_fn done)
  -> status
{ return impl_->completion_waiter_.enqueue(semaphore, fence, std::move(stop), std::move(done)); }

auto queue_context::prepare_borrowed_fence_wait(detail::stop_fn stop, detail::done_fn done)
  -> result<std::unique_ptr<detail::prepared_fence_wait>>
{ return impl_->completion_waiter_.prepare(std::move(stop), std::move(done), false); }

auto queue_context::enqueue_host(detail::host_task_fn task) -> status
{ return impl_->host_agent_.enqueue(std::move(task)); }

auto detail::post_host(queue_context *ctx, host_task_fn task) -> status
{
  if (ctx == nullptr) { return fail(errc::invalid_argument, "scheduler has no queue context"); }
  return ctx->impl_->host_agent_.post(std::move(task));
}

auto detail::submit_queue_marker(queue_context &ctx, stop_fn stop, done_fn done) -> status
{
  auto prepared = ctx.impl_->completion_waiter_.prepare(std::move(stop), std::move(done), true);
  if (!prepared) { return fail(prepared); }
  VkFence fence{ VK_NULL_HANDLE };
  {
    auto const guard = ctx.lock_queue();
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (auto created = vkCreateFence(ctx.device(), &info, nullptr, &fence); created != VK_SUCCESS) {
      return fail(created, "vkCreateFence failed for schedule");
    }
    if (auto submitted = dispatch_queue_submit(ctx.queue(), 0, nullptr, fence); submitted != VK_SUCCESS) {
      vkDestroyFence(ctx.device(), fence, nullptr);
      return fail(submitted, "vkQueueSubmit failed for schedule");
    }
  }
  (*prepared)->arm(fence);
  return {};
}

auto queue_context::submit_and_wait(VkCommandBuffer cmd) const -> status
{
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence{ VK_NULL_HANDLE };
  if (VkResult const create_result = vkCreateFence(device(), &fence_info, nullptr, &fence);
    create_result != VK_SUCCESS) {
    return fail(create_result, "vkCreateFence failed");
  }

  std::array<VkCommandBuffer, 1> const commands{ cmd };
  auto submitted = submit(queue_submit{ .command_buffers_ = commands, .fence_ = fence });
  if (!submitted) {
    vkDestroyFence(device(), fence, nullptr);
    return submitted;
  }
  if (VkResult const wait_result = detail::dispatch_wait_for_fences(device(), 1, &fence, VK_TRUE, UINT64_MAX);
    wait_result != VK_SUCCESS) {
    // A failed wait does not prove that a submitted command buffer has retired.
    // The test dispatch can fail this call while real GPU work remains pending.
    // Keep the fence and command buffer alive unless the real wait confirms retirement.
    (void)detail::wait_for_retirement(device(), 1, &fence);
    vkDestroyFence(device(), fence, nullptr);
    return fail(wait_result, "vkWaitForFences failed");
  }
  vkDestroyFence(device(), fence, nullptr);
  return {};
}

auto queue_context::submit_async(VkCommandBuffer cmd, VkSemaphore *out_semaphore, VkFence *out_fence) const -> status
{
  if (out_semaphore == nullptr) { return fail(errc::invalid_argument, "submit_async requires out_semaphore"); }

  VkSemaphoreCreateInfo semaphore_info{};
  semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkSemaphore sem{ VK_NULL_HANDLE };
  if (VkResult const sem_result = vkCreateSemaphore(device(), &semaphore_info, nullptr, &sem);
    sem_result != VK_SUCCESS) {
    return fail(sem_result, "vkCreateSemaphore failed");
  }

  VkFence fence{ VK_NULL_HANDLE };
  if (out_fence != nullptr) {
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (VkResult const fence_result = vkCreateFence(device(), &fence_info, nullptr, &fence);
      fence_result != VK_SUCCESS) {
      vkDestroySemaphore(device(), sem, nullptr);
      return fail(fence_result, "vkCreateFence failed");
    }
    *out_fence = fence;
  }

  std::array<VkCommandBuffer, 1> const commands{ cmd };
  std::array<semaphore_submit, 1> const signals{ semaphore_submit{ .semaphore_ = sem } };
  auto submitted = submit(queue_submit{ .command_buffers_ = commands, .signals_ = signals, .fence_ = fence });
  if (!submitted) {
    vkDestroySemaphore(device(), sem, nullptr);
    if (fence != VK_NULL_HANDLE) { vkDestroyFence(device(), fence, nullptr); }
    if (out_fence != nullptr) { *out_fence = VK_NULL_HANDLE; }
    return submitted;
  }
  *out_semaphore = sem;
  return {};
}

auto queue_context::submit(queue_submit const &info) const -> status
{ return detail::submit(info, queue(), impl_->queue_mutex_); }

}// namespace vkexec
