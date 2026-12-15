#include "frame.hpp"
#include "glfw_window.hpp"
#include "graphics_pipeline.hpp"
#include "load_gltf_mesh.hpp"
#include "scene.hpp"
#include "sync_wait_helpers.hpp"
#include <utility>
#include <vulkan/vulkan_core.h>


#include <cstddef>
#include <cstdint>

namespace vkexec::examples::async_compute {

namespace {
  auto bind_graphics(VkCommandBuffer cmd, graphics_pipeline const &pipeline) -> void
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.handle());
    auto *const descriptors = pipeline.descriptors();
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout(), 0, 1, &descriptors, 0, nullptr);
  }

  auto bind_mesh(VkCommandBuffer cmd, VkBuffer vertices, VkBuffer indices, VkExtent2D extent) -> void
  {
    vkexec::examples::set_viewport(cmd, extent);
    VkDeviceSize const offset{};
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices, &offset);
    vkCmdBindIndexBuffer(cmd, indices, 0, VK_INDEX_TYPE_UINT32);
  }

  struct queue_transfer
  {
    std::uint32_t source_;
    std::uint32_t destination_;
  };

  struct command_recorder
  {
    frame_resources const *frame_{};
    vkexec::examples::gltf_mesh_data const *scene_{};
    VkBuffer vertices_{};
    VkBuffer indices_{};
    vkexec::examples::swapchain_image present_frame_{};
    vkexec::examples::glfw_window *win_{};
    VkCommandBuffer cmd_{};
    frame_phase phase_{};
    bool transfer_{};
    std::uint32_t graphics_family_{};
    std::uint32_t compute_family_{};
    VkImageLayout prior_{};

    static constexpr auto memory_access =
      VkAccessFlags{ VK_ACCESS_MEMORY_READ_BIT } | VkAccessFlags{ VK_ACCESS_MEMORY_WRITE_BIT };
    auto transition(VkImage image, VkImageSubresourceRange range, VkImageLayout before, VkImageLayout after) const
      -> void
    {
      VkImageMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      barrier.srcAccessMask = before == VK_IMAGE_LAYOUT_UNDEFINED ? 0U : memory_access;
      barrier.dstAccessMask = memory_access;
      barrier.oldLayout = before;
      barrier.newLayout = after;
      barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.image = image;
      barrier.subresourceRange = range;
      vkCmdPipelineBarrier(cmd_,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &barrier);
    }

    auto handoff(VkImage image,
      VkImageLayout layout,
      VkPipelineStageFlags source,
      VkPipelineStageFlags destination,
      VkAccessFlags source_access,
      VkAccessFlags destination_access,
      queue_transfer queues) const -> void
    {
      VkImageMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      barrier.srcAccessMask = source_access;
      barrier.dstAccessMask = destination_access;
      barrier.oldLayout = layout;
      barrier.newLayout = layout;
      barrier.srcQueueFamilyIndex = queues.source_;
      barrier.dstQueueFamilyIndex = queues.destination_;
      barrier.image = image;
      barrier.subresourceRange = color_range();
      vkCmdPipelineBarrier(cmd_, source, destination, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    auto shader_dependency(VkPipelineStageFlags stage, VkAccessFlags destination_access) const -> void
    {
      VkMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      barrier.srcAccessMask = memory_access;
      barrier.dstAccessMask = destination_access;
      vkCmdPipelineBarrier(cmd_, stage, stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    auto record_graphics() const -> void
    {
      auto const &frame = *frame_;
      auto const &scene = *scene_;
      auto *const vertices = vertices_;
      auto *const indices = indices_;
      auto *const cmd = cmd_;
      auto const transfer = transfer_;
      auto const graphics_family = graphics_family_;
      auto const compute_family = compute_family_;
      auto const prior = prior_;

      transition(frame.shadow_.depth_image(), depth_range(), prior, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
      begin_offscreen_pass(cmd, frame.shadow_);
      bind_graphics(cmd, frame.shadow_pipeline_);
      bind_mesh(cmd, vertices, indices, frame.shadow_.extent());
      for (auto const &draw : scene.draws_) { vkCmdDrawIndexed(cmd, draw.index_count_, 1, draw.first_index_, 0, 0); }
      vkCmdEndRenderPass(cmd);
      transition(frame.shadow_.depth_image(),
        depth_range(),
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      transition(frame.hdr_.color_image(0), color_range(), prior, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      transition(frame.hdr_.depth_image(),
        depth_range(),
        frame.initialized_ ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
      begin_offscreen_pass(cmd, frame.hdr_);
      bind_mesh(cmd, vertices, indices, frame.hdr_.extent());
      for (auto const &draw : scene.draws_) {
        if (draw.material_index_ < 0 || std::cmp_greater_equal(draw.material_index_, frame.forward_.size())) {
          vkexec::examples::fail_check("Bonza primitive has no base-color material");
        }
        bind_graphics(cmd, frame.forward_.at(static_cast<std::size_t>(draw.material_index_)));
        vkCmdDrawIndexed(cmd, draw.index_count_, 1, draw.first_index_, 0, 0);
      }
      vkCmdEndRenderPass(cmd);
      transition(frame.hdr_.color_image(0),
        color_range(),
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      if (transfer) {
        handoff(frame.hdr_.color_image(0),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          memory_access,
          0,
          queue_transfer{ .source_ = graphics_family, .destination_ = compute_family });
        if (frame.initialized_) {
          handoff(frame.bloom_.back().image_.handle(),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            0,
            queue_transfer{ .source_ = graphics_family, .destination_ = compute_family });
        }
      }
    }

    auto record_compute() const -> void
    {
      auto const &frame = *frame_;
      auto *const cmd = cmd_;
      auto const phase = phase_;
      auto const transfer = transfer_;
      auto const graphics_family = graphics_family_;
      auto const compute_family = compute_family_;
      auto const prior = prior_;

      if (transfer) {
        handoff(frame.hdr_.color_image(0),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0,
          VK_ACCESS_SHADER_READ_BIT,
          queue_transfer{ .source_ = graphics_family, .destination_ = compute_family });
        if (frame.initialized_) {
          handoff(frame.bloom_.back().image_.handle(),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            memory_access,
            queue_transfer{ .source_ = graphics_family, .destination_ = compute_family });
        }
      } else if (phase == frame_phase::compute) {
        shader_dependency(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, memory_access);
      }
      for (bloom_pass const &pass : frame.passes_) {
        auto const &output = frame.bloom_.at(pass.output_index_);
        transition(output.image_.handle(), color_range(), prior, VK_IMAGE_LAYOUT_GENERAL);
        bloom_params const params{ .resolution_ = { output.extent_.width, output.extent_.height },
          .inv_resolution_ = { 1.0F / static_cast<float>(output.extent_.width),
            1.0F / static_cast<float>(output.extent_.height) },
          .inv_input_resolution_ = { 1.0F / static_cast<float>(pass.input_extent_.width),
            1.0F / static_cast<float>(pass.input_extent_.height) } };
        pass.pipeline_->bind(cmd, pass.set_);
        vkCmdPushConstants(cmd, pass.pipeline_->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        vkCmdDispatch(cmd,
          (output.extent_.width + local_size - 1) / local_size,
          (output.extent_.height + local_size - 1) / local_size,
          1);
        transition(
          output.image_.handle(), color_range(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      }
      if (transfer) {
        handoff(frame.hdr_.color_image(0),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          VK_ACCESS_SHADER_READ_BIT,
          0,
          queue_transfer{ .source_ = compute_family, .destination_ = graphics_family });
        handoff(frame.bloom_.back().image_.handle(),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          memory_access,
          0,
          queue_transfer{ .source_ = compute_family, .destination_ = graphics_family });
      }
    }

    auto record_composite() const -> void
    {
      auto const &frame = *frame_;
      auto const present_frame = present_frame_;
      auto &win = *win_;
      auto *const cmd = cmd_;
      auto const phase = phase_;
      auto const transfer = transfer_;
      auto const graphics_family = graphics_family_;
      auto const compute_family = compute_family_;

      if (transfer) {
        handoff(frame.hdr_.color_image(0),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          0,
          VK_ACCESS_SHADER_READ_BIT,
          queue_transfer{ .source_ = compute_family, .destination_ = graphics_family });
        handoff(frame.bloom_.back().image_.handle(),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          0,
          VK_ACCESS_SHADER_READ_BIT,
          queue_transfer{ .source_ = compute_family, .destination_ = graphics_family });
      } else if (phase == frame_phase::composite) {
        shader_dependency(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      }
      VkClearColorValue const clear{ .float32 = { 0.08F, 0.09F, 0.12F, 1.0F } };
      vkexec::examples::begin_color_pass(
        cmd, win.render_pass(), present_frame.framebuffer_, present_frame.extent_, clear);
      bind_graphics(cmd, frame.composite_);
      vkexec::examples::set_viewport(cmd, present_frame.extent_);
      vkCmdDraw(cmd, fullscreen_vertices, 1, 0, 0);
      vkCmdEndRenderPass(cmd);
    }
  };
}// namespace

auto record_commands(frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::examples::swapchain_image present_frame,
  vkexec::examples::glfw_window &win,
  VkCommandBuffer cmd,
  frame_phase phase,
  bool transfer,
  std::uint32_t graphics_family,
  std::uint32_t compute_family) -> void
{
  command_recorder const recorder{
    .frame_ = &frame,
    .scene_ = &scene,
    .vertices_ = vertices,
    .indices_ = indices,
    .present_frame_ = present_frame,
    .win_ = &win,
    .cmd_ = cmd,
    .phase_ = phase,
    .transfer_ = transfer,
    .graphics_family_ = graphics_family,
    .compute_family_ = compute_family,
    .prior_ = frame.initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
  };
  if (phase == frame_phase::graphics || phase == frame_phase::all) { recorder.record_graphics(); }
  if (phase == frame_phase::compute || phase == frame_phase::all) { recorder.record_compute(); }
  if (phase == frame_phase::composite || phase == frame_phase::all) { recorder.record_composite(); }
}

}// namespace vkexec::examples::async_compute
