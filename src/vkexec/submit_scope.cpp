#include <vkexec/detail/submit_scope.hpp>

#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/queue_context.hpp>

#include "detail/test_vulkan_dispatch.hpp"

#include <vulkan/vulkan_core.h>

#include <system_error>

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
    host.observe_result(result);
    host.release_command_pool(pool);
    return fail(result, "vkAllocateCommandBuffers failed");
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (VkResult const result = vkBeginCommandBuffer(cmd_buf, &begin); result != VK_SUCCESS) {
    host.observe_result(result);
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
  if (cmd_ == VK_NULL_HANDLE) { return fail(std::errc::invalid_argument, "submit_scope has no command buffer"); }
  if (VkResult const result = vkEndCommandBuffer(cmd_); result != VK_SUCCESS) {
    state_->observe_result(result);
    return fail(result, "vkEndCommandBuffer failed");
  }
  return {};
}

auto submit_scope::release() noexcept -> void
{
  if (state_ == nullptr) { return; }

  if (cmd_ != VK_NULL_HANDLE) {
    vkFreeCommandBuffers(state_->device(), pool_, 1, &cmd_);
    cmd_ = VK_NULL_HANDLE;
  }
  state_->release_command_pool(pool_);
  pool_ = VK_NULL_HANDLE;
  state_ = nullptr;
}

}// namespace vkexec::detail
