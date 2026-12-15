#include <vkexec/config.hpp>
#include <vkexec/submit_scope.hpp>

#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/result.hpp>

#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"

#include <vulkan/vulkan_core.h>

#include <exception>
#include <utility>

namespace vkexec::detail {

auto submit_scope::open(queue_context &host) -> result<submit_scope>
{
  VKEXEC_TRY_ASSIGN(pool, host.acquire_command_pool());
  VkCommandBufferAllocateInfo allocate_info{};
  allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocate_info.commandPool = pool;
  allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocate_info.commandBufferCount = 1;
  VkCommandBuffer cmd_buf{ VK_NULL_HANDLE };
  if (VkResult const result = dispatch_allocate_command_buffers(host.device(), &allocate_info, &cmd_buf);
    result != VK_SUCCESS) {
    host.release_command_pool(pool);
    return fail(result, "vkAllocateCommandBuffers failed");
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (VkResult const result = vkBeginCommandBuffer(cmd_buf, &begin); result != VK_SUCCESS) {
    vkFreeCommandBuffers(host.device(), pool, 1, &cmd_buf);
    host.release_command_pool(pool);
    return fail(result, "vkBeginCommandBuffer failed");
  }

  submit_scope scope;
  scope.state_ = &host;
  scope.pool_ = pool;
  scope.cmd_ = cmd_buf;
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
  if (state_ == nullptr) { return; }

#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    if (cmd_ != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(state_->device(), pool_, 1, &cmd_);
      cmd_ = VK_NULL_HANDLE;
    }
    state_->release_command_pool(pool_);
    pool_ = VK_NULL_HANDLE;

    state_ = nullptr;
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    // Cleanup is an RAII/noexcept boundary. If object synchronization fails,
    // Vulkan loans cannot be safely reclaimed or propagated to the caller.
    std::terminate();
  }
#endif
}

// Same reclaim order as completion_waiter: wait, then destroy owned sync objects.
auto reclaim_submission_sync(queue_context const &ctx, VkSemaphore semaphore, VkFence fence) noexcept -> void
{
  if (fence != VK_NULL_HANDLE) {
    (void)wait_for_retirement(ctx.device(), 1, &fence);
  } else {
    auto const lock = ctx.lock_queue();
    (void)wait_for_queue_retirement(ctx.queue());
  }
  if (semaphore != VK_NULL_HANDLE) { vkDestroySemaphore(ctx.device(), semaphore, nullptr); }
  if (fence != VK_NULL_HANDLE) { vkDestroyFence(ctx.device(), fence, nullptr); }
}

auto enter_submit_scope(queue_context *ctx) -> enter_submit_scope_sender { return { .state_ = ctx }; }

auto enter_submit_scope(queue_context &ctx) -> enter_submit_scope_sender { return enter_submit_scope(&ctx); }

auto submit_and_wait(submit_scope scope) -> submit_and_wait_sender
{ return submit_and_wait_sender{ .scope_ = std::move(scope) }; }

auto submit_fence(submit_scope scope) -> submit_fence_sender
{ return submit_fence_sender{ .scope_ = std::move(scope) }; }

}// namespace vkexec::detail
