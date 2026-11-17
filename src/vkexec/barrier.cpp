#include "vkexec/detail/test_vulkan_dispatch.hpp"
#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>

#include <vkexec/context.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec {

namespace detail {

  auto validate_scope(VkPipelineStageFlags stage, VkAccessFlags access) -> status
  {
    if (stage == 0 && access != 0) {
      return fail(errc::invalid_argument, "a NONE stage requires an empty access mask");
    }
    return {};
  }

  auto legacy_scope_stage(VkPipelineStageFlags stage, VkAccessFlags access, bool source) -> result<VkPipelineStageFlags>
  {
    VKEXEC_TRY(validate_scope(stage, access));
    if (stage == 0) { return source ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT; }
    return stage;
  }

}// namespace detail

auto memory_barrier(context &ctx, VkCommandBuffer cmd, memory_barrier_params const &params) -> status
{
  VKEXEC_TRY(detail::validate_scope(params.src_stage_, params.src_access_));
  VKEXEC_TRY(detail::validate_scope(params.dst_stage_, params.dst_access_));
  VKEXEC_TRY_ASSIGN(src_stage, detail::legacy_scope_stage(params.src_stage_, params.src_access_, true));
  VKEXEC_TRY_ASSIGN(dst_stage, detail::legacy_scope_stage(params.dst_stage_, params.dst_access_, false));
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = params.src_access_;
  barrier.dstAccessMask = params.dst_access_;
  detail::dispatch_pipeline_barrier(ctx.device(), cmd, src_stage, dst_stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  return {};
}

auto buffer_barrier(context &ctx, VkCommandBuffer cmd, buffer_barrier_params const &params) -> status
{
  if (params.buffer_ == VK_NULL_HANDLE || params.size_ == 0) {
    return fail(errc::invalid_argument, "buffer_barrier requires a buffer and nonzero size");
  }
  VKEXEC_TRY(detail::validate_scope(params.src_stage_, params.src_access_));
  VKEXEC_TRY(detail::validate_scope(params.dst_stage_, params.dst_access_));
  VKEXEC_TRY_ASSIGN(src_stage, detail::legacy_scope_stage(params.src_stage_, params.src_access_, true));
  VKEXEC_TRY_ASSIGN(dst_stage, detail::legacy_scope_stage(params.dst_stage_, params.dst_access_, false));
  VkBufferMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  barrier.srcAccessMask = params.src_access_;
  barrier.dstAccessMask = params.dst_access_;
  barrier.srcQueueFamilyIndex = params.src_queue_family_;
  barrier.dstQueueFamilyIndex = params.dst_queue_family_;
  barrier.buffer = params.buffer_;
  barrier.offset = params.offset_;
  barrier.size = params.size_;
  detail::dispatch_pipeline_barrier(ctx.device(), cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  return {};
}

auto image_barrier(context &ctx, VkCommandBuffer cmd, image_barrier_params const &params) -> status
{
  if (params.image_ == VK_NULL_HANDLE || params.range_.aspectMask == 0 || params.range_.levelCount == 0
      || params.range_.layerCount == 0) {
    return fail(errc::invalid_argument, "image_barrier requires an image and nonempty subresource range");
  }
  VKEXEC_TRY(detail::validate_scope(params.src_stage_, params.src_access_));
  VKEXEC_TRY(detail::validate_scope(params.dst_stage_, params.dst_access_));
  VKEXEC_TRY_ASSIGN(src_stage, detail::legacy_scope_stage(params.src_stage_, params.src_access_, true));
  VKEXEC_TRY_ASSIGN(dst_stage, detail::legacy_scope_stage(params.dst_stage_, params.dst_access_, false));
  VkImageMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.srcAccessMask = params.src_access_;
  barrier.dstAccessMask = params.dst_access_;
  barrier.oldLayout = params.old_layout_;
  barrier.newLayout = params.new_layout_;
  barrier.srcQueueFamilyIndex = params.src_queue_family_;
  barrier.dstQueueFamilyIndex = params.dst_queue_family_;
  barrier.image = params.image_;
  barrier.subresourceRange = params.range_;
  detail::dispatch_pipeline_barrier(ctx.device(), cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  return {};
}

namespace barrier {

  auto transfer_to_compute_t::operator()(context &ctx, VkCommandBuffer cmd) const -> status
  {
    return memory_barrier(ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
        .dst_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .src_access_ = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dst_access_ = VkAccessFlags{ VK_ACCESS_SHADER_READ_BIT } | VK_ACCESS_SHADER_WRITE_BIT });
  }

  auto compute_to_compute_t::operator()(context &ctx, VkCommandBuffer cmd) const -> status
  {
    return memory_barrier(ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .dst_stage_ =
          VkPipelineStageFlags{ VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT } | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        .src_access_ = VK_ACCESS_SHADER_WRITE_BIT,
        .dst_access_ = VkAccessFlags{ VK_ACCESS_SHADER_READ_BIT } | VK_ACCESS_SHADER_WRITE_BIT
                       | VK_ACCESS_INDIRECT_COMMAND_READ_BIT });
  }

  auto compute_to_graphics_t::operator()(context &ctx, VkCommandBuffer cmd) const -> status
  {
    return memory_barrier(ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .dst_stage_ = VkPipelineStageFlags{ VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT } | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                      | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        .src_access_ = VK_ACCESS_SHADER_WRITE_BIT,
        .dst_access_ = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT });
  }

  auto graphics_to_compute_t::operator()(context &ctx, VkCommandBuffer cmd) const -> status
  {
    return memory_barrier(ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        .dst_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .src_access_ = VK_ACCESS_SHADER_READ_BIT,
        .dst_access_ = VK_ACCESS_SHADER_WRITE_BIT });
  }

  auto compute_read_t::operator()(context &ctx, VkCommandBuffer cmd) const -> status
  {
    return memory_barrier(ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .dst_stage_ = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        .src_access_ = VK_ACCESS_SHADER_WRITE_BIT,
        .dst_access_ = VK_ACCESS_SHADER_READ_BIT });
  }

}// namespace barrier

}// namespace vkexec
