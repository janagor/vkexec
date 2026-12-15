#include <vkexec/config.hpp>
#include <vkexec/submit_scope.hpp>

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>

#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"

#include <vulkan/vulkan_core.h>

#include <exception>
#include <utility>

namespace vkexec::detail {

auto submit_scope::open(context &host) -> result<submit_scope> { return open(host, host.compute_queue_ref()); }

auto submit_scope::open(context &host, queue_ref queue) -> result<submit_scope>
{
  if (queue.queue_ == VK_NULL_HANDLE || queue.family_ == VK_QUEUE_FAMILY_IGNORED) {
    return fail(errc::invalid_argument, "submit_scope requires a valid queue");
  }
  VKEXEC_TRY_ASSIGN(pool, host.acquire_command_pool(queue.family_));
  VkCommandBufferAllocateInfo allocate_info{};
  allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocate_info.commandPool = pool;
  allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocate_info.commandBufferCount = 1;
  VkCommandBuffer cmd_buf{ VK_NULL_HANDLE };
  if (VkResult const result = dispatch_allocate_command_buffers(host.device(), &allocate_info, &cmd_buf);
    result != VK_SUCCESS) {
    host.release_command_pool(queue.family_, pool);
    return fail(result, "vkAllocateCommandBuffers failed");
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (VkResult const result = vkBeginCommandBuffer(cmd_buf, &begin); result != VK_SUCCESS) {
    vkFreeCommandBuffers(host.device(), pool, 1, &cmd_buf);
    host.release_command_pool(queue.family_, pool);
    return fail(result, "vkBeginCommandBuffer failed");
  }

  submit_scope scope;
  scope.state_ = context_access::state(host);
  scope.pool_ = pool;
  scope.cmd_ = cmd_buf;
  scope.queue_ = queue;
  return scope;
}

// NOLINTNEXTLINE(readability-make-member-function-const) -- ends Vulkan recording; not logically const
auto submit_scope::end_recording() -> status
{
  if (cmd_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "submit_scope has no command buffer"); }
  if (VkResult const result = vkEndCommandBuffer(cmd_); result != VK_SUCCESS) {
    return fail(result, "vkEndCommandBuffer failed");
  }
  return {};
}

auto submit_scope::release() noexcept -> void
{
  if (!state_) { return; }

  auto facade = context_access::facade(state_);

#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    if (cmd_ != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(facade.device(), pool_, 1, &cmd_);
      cmd_ = VK_NULL_HANDLE;
    }
    facade.release_command_pool(queue_.family_, pool_);
    pool_ = VK_NULL_HANDLE;

    state_.reset();
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    // Cleanup is an RAII/noexcept boundary. If object synchronization fails,
    // Vulkan loans cannot be safely reclaimed or propagated to the caller.
    std::terminate();
  }
#endif
}

// Same reclaim order as completion_waiter: wait, then destroy owned sync objects.
auto reclaim_submission_sync(context const &ctx, VkQueue fallback_queue, VkSemaphore semaphore, VkFence fence) noexcept
  -> void
{
  if (fence != VK_NULL_HANDLE) {
    (void)wait_for_retirement(ctx.device(), 1, &fence);
  } else if (fallback_queue != VK_NULL_HANDLE) {
    auto const lock = ctx.lock_queue(fallback_queue);
    (void)wait_for_queue_retirement(fallback_queue);
  } else if (semaphore != VK_NULL_HANDLE) {
    std::terminate();
  }
  if (semaphore != VK_NULL_HANDLE) { vkDestroySemaphore(ctx.device(), semaphore, nullptr); }
  if (fence != VK_NULL_HANDLE) { vkDestroyFence(ctx.device(), fence, nullptr); }
}

auto enter_submit_scope(context *ctx) -> enter_submit_scope_sender
{ return enter_submit_scope(ctx != nullptr ? context_access::state(*ctx) : context_handle{}); }

auto enter_submit_scope(context_handle state) -> enter_submit_scope_sender
{
  queue_ref queue{};
  if (state) {
    auto facade = context_access::facade(state);
    queue = facade.compute_queue_ref();
  }
  return enter_submit_scope_sender{ .state_ = std::move(state), .queue_ = queue };
}

auto enter_submit_scope(context &ctx) -> enter_submit_scope_sender { return enter_submit_scope(&ctx); }

auto enter_submit_scope(context &ctx, queue_ref queue) -> enter_submit_scope_sender
{ return enter_submit_scope_sender{ .state_ = context_access::state(ctx), .queue_ = queue }; }

auto submit_and_wait(submit_scope scope) -> submit_and_wait_sender
{ return submit_and_wait_sender{ .scope_ = std::move(scope) }; }

auto submit_fence(submit_scope scope) -> submit_fence_sender
{ return submit_fence_sender{ .scope_ = std::move(scope) }; }

}// namespace vkexec::detail
