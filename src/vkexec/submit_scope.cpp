#include <vkexec/config.hpp>
#include <vkexec/submit_scope.hpp>

#include <vkexec/context.hpp>
#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/result.hpp>

#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <utility>
#include <vector>

namespace vkexec {

auto write_storage_descriptors(VkDevice device, VkDescriptorSet set, std::span<storage_binding const> buffers) -> void
{
  if (buffers.empty()) { return; }
  std::vector<VkDescriptorBufferInfo> buf_infos(buffers.size());
  std::vector<VkWriteDescriptorSet> writes(buffers.size());
  std::size_t index = 0;
  for (storage_binding const &buffer : buffers) {
    buf_infos.at(index).buffer = buffer.buffer_;
    buf_infos.at(index).offset = 0;
    buf_infos.at(index).range = buffer.byte_size_;
    writes.at(index).sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes.at(index).dstSet = set;
    writes.at(index).dstBinding = buffer.binding_;
    writes.at(index).descriptorCount = 1;
    writes.at(index).descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes.at(index).pBufferInfo = &buf_infos.at(index);
    ++index;
  }
  vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

auto write_resource_descriptors(VkDevice device, VkDescriptorSet set, std::span<resource_binding const> resources)
  -> void
{
  if (resources.empty()) { return; }
  std::vector<VkDescriptorBufferInfo> buffer_infos(resources.size());
  std::vector<VkDescriptorImageInfo> image_infos(resources.size());
  std::vector<VkWriteDescriptorSet> writes(resources.size());
  std::size_t index = 0;
  for (resource_binding const &binding : resources) {
    VkWriteDescriptorSet &write = writes.at(index);
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding.slot_;
    write.descriptorCount = 1;
    switch (binding.resource_.kind_) {
    case resource_kind::storage_buffer:
      buffer_infos.at(index).buffer = binding.resource_.buffer_;
      buffer_infos.at(index).range = binding.resource_.byte_size_;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write.pBufferInfo = &buffer_infos.at(index);
      break;
    case resource_kind::storage_image:
      image_infos.at(index).imageView = binding.resource_.image_view_;
      image_infos.at(index).imageLayout = binding.resource_.image_layout_;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      write.pImageInfo = &image_infos.at(index);
      break;
    case resource_kind::sampled_image:
      image_infos.at(index).imageView = binding.resource_.image_view_;
      image_infos.at(index).imageLayout = binding.resource_.image_layout_;
      write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      write.pImageInfo = &image_infos.at(index);
      break;
    case resource_kind::sampler:
      image_infos.at(index).sampler = binding.resource_.sampler_;
      write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
      write.pImageInfo = &image_infos.at(index);
      break;
    }
    ++index;
  }
  vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

namespace detail {

  auto descriptor_cleanup::release(context const &ctx) -> void
  {
    for (allocated_set const &item : allocated_) {
      auto const lock = descriptor_pool_access::lock(ctx, item.pool_);
      vkFreeDescriptorSets(ctx.device(), item.pool_, 1, &item.set_);
    }
    allocated_.clear();
    sets_.clear();
  }

  auto storage_bindings_equal(std::span<storage_binding const> lhs, std::span<storage_binding const> rhs) -> bool
  {
    return lhs.size() == rhs.size()
           && std::equal(lhs.begin(),
             lhs.end(),
             rhs.begin(),
             [](storage_binding const &left, storage_binding const &right) -> bool {
               return left.buffer_ == right.buffer_ && left.byte_size_ == right.byte_size_
                      && left.binding_ == right.binding_;
             });
  }

  auto allocate_compute_set(context const &ctx,
    handles::compute_pipeline &pipe,
    std::span<storage_binding const> buffers) -> result<VkDescriptorSet>
  {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pipe.descriptor_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe.set_layout_;
    VkDescriptorSet set{ VK_NULL_HANDLE };
    {
      auto const lock = descriptor_pool_access::lock(ctx, pipe.descriptor_pool_);
      if (VkResult const result = vkAllocateDescriptorSets(ctx.device(), &dsai, &set); result != VK_SUCCESS) {
        return fail(result, "vkAllocateDescriptorSets failed");
      }
    }
    write_storage_descriptors(ctx.device(), set, buffers);
    return set;
  }

  auto bind_or_allocate_set(context const &ctx,
    handles::compute_pipeline &pipe,
    std::span<storage_binding const> buffers,
    descriptor_cleanup &cleanup) -> result<VkDescriptorSet>
  {
    // Reuse a set already allocated for this pipeline in the same submit when bindings match.
    auto found = std::ranges::find_if(cleanup.sets_,
      [&pipe](descriptor_cleanup::pipeline_set_entry const &entry) -> bool { return entry.pipeline_ == &pipe; });
    bool const has_existing = found != cleanup.sets_.end();
    if (has_existing && storage_bindings_equal(found->buffers_, buffers)) { return found->set_; }

    // Prepare all potentially throwing storage before acquiring the descriptor set.
    std::vector<storage_binding> owned_buffers{ buffers.begin(), buffers.end() };
    if (!has_existing) { cleanup.sets_.reserve(cleanup.sets_.size() + 1); }
    cleanup.allocated_.reserve(cleanup.allocated_.size() + 1);

    auto set = allocate_compute_set(ctx, pipe, buffers);
    if (!set) { return fail(set); }
    auto *allocated = expected_take(set);
    descriptor_cleanup::pipeline_set_entry entry{
      .pipeline_ = &pipe,
      .buffers_ = std::move(owned_buffers),
      .set_ = allocated,
    };
    cleanup.track(pipe.descriptor_pool_, allocated);
    if (has_existing) {
      *found = std::move(entry);
    } else {
      cleanup.sets_.push_back(std::move(entry));
    }
    return allocated;
  }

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
    // Always free cmd before descriptors so a failed submit still returns loans.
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

      cleanup_.release(facade);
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
  auto
    reclaim_submission_sync(context const &ctx, VkQueue fallback_queue, VkSemaphore semaphore, VkFence fence) noexcept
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

}// namespace detail
}// namespace vkexec
