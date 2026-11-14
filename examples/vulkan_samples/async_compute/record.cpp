#include "frame.hpp"

#include <vkexec/barrier.hpp>
#include <vkexec/pass.hpp>

#include <cstddef>
#include <cstdint>

namespace vkexec::examples::async_compute {

auto record_commands(vkexec::context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::acquired_frame present_frame,
  vkexec::examples::glfw_presenter &win,
  VkCommandBuffer cmd,
  frame_phase phase,
  bool transfer,
  std::uint32_t graphics_family,
  std::uint32_t compute_family) -> vkexec::status
{
  constexpr auto memory_access =
    VkAccessFlags{ VK_ACCESS_MEMORY_READ_BIT } | VkAccessFlags{ VK_ACCESS_MEMORY_WRITE_BIT };
  auto transition =
    [&](VkImage image, VkImageSubresourceRange range, VkImageLayout before, VkImageLayout after) -> vkexec::status {
    return vkexec::image_barrier(ctx,
      cmd,
      vkexec::image_barrier_params{ .image_ = image,
        .range_ = range,
        .old_layout_ = before,
        .new_layout_ = after,
        .src_stage_ = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        .dst_stage_ = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        .src_access_ = before == VK_IMAGE_LAYOUT_UNDEFINED ? 0U : memory_access,
        .dst_access_ = memory_access });
  };
  auto handoff = [&](VkImage image,
                   VkImageLayout layout,
                   VkPipelineStageFlags source,
                   VkPipelineStageFlags destination,
                   VkAccessFlags source_access,
                   VkAccessFlags destination_access,
                   std::uint32_t source_family,
                   std::uint32_t destination_family) -> vkexec::status {
    return vkexec::image_barrier(ctx,
      cmd,
      vkexec::image_barrier_params{ .image_ = image,
        .range_ = color_range(),
        .old_layout_ = layout,
        .new_layout_ = layout,
        .src_stage_ = source,
        .dst_stage_ = destination,
        .src_access_ = source_access,
        .dst_access_ = destination_access,
        .src_queue_family_ = source_family,
        .dst_queue_family_ = destination_family });
  };
  bool const graphics = phase == frame_phase::graphics || phase == frame_phase::all;
  bool const compute = phase == frame_phase::compute || phase == frame_phase::all;
  bool const composite = phase == frame_phase::composite || phase == frame_phase::all;
  auto prior = frame.initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
  if (graphics) {
    VKEXEC_TRY(
      transition(frame.shadow_.depth_image(), depth_range(), prior, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
    begin_offscreen_pass(cmd, frame.shadow_);
    for (auto const &draw : scene.draws_) {
      frame.shadow_pipeline_.record_draw(cmd,
        frame.shadow_.extent(),
        vkexec::mesh_draw{ .vertex_buffer_ = vertices,
          .index_buffer_ = indices,
          .index_count_ = draw.index_count_,
          .first_index_ = draw.first_index_ });
    }
    vkCmdEndRenderPass(cmd);
    VKEXEC_TRY(transition(frame.shadow_.depth_image(),
      depth_range(),
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    VKEXEC_TRY(transition(frame.hdr_.color_image(0), color_range(), prior, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL));
    VKEXEC_TRY(transition(frame.hdr_.depth_image(),
      depth_range(),
      frame.initialized_ ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
    begin_offscreen_pass(cmd, frame.hdr_);
    for (auto const &draw : scene.draws_) {
      if (draw.material_index_ < 0 || std::cmp_greater_equal(draw.material_index_, frame.forward_.size())) {
        vkexec::examples::fail_check("Bonza primitive has no base-color material");
      }
      frame.forward_.at(static_cast<std::size_t>(draw.material_index_))
        .record_draw(cmd,
          frame.hdr_.extent(),
          vkexec::mesh_draw{ .vertex_buffer_ = vertices,
            .index_buffer_ = indices,
            .index_count_ = draw.index_count_,
            .first_index_ = draw.first_index_ });
    }
    vkCmdEndRenderPass(cmd);
    VKEXEC_TRY(transition(frame.hdr_.color_image(0),
      color_range(),
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    if (transfer) {
      VKEXEC_TRY(handoff(frame.hdr_.color_image(0),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        memory_access,
        0,
        graphics_family,
        compute_family));
      if (frame.initialized_) {
        VKEXEC_TRY(handoff(frame.bloom_.back().image_.handle(),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          VK_ACCESS_SHADER_READ_BIT,
          0,
          graphics_family,
          compute_family));
      }
    }
  }
  if (compute) {
    if (transfer) {
      VKEXEC_TRY(handoff(frame.hdr_.color_image(0),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        VK_ACCESS_SHADER_READ_BIT,
        graphics_family,
        compute_family));
      if (frame.initialized_) {
        VKEXEC_TRY(handoff(frame.bloom_.back().image_.handle(),
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0,
          memory_access,
          graphics_family,
          compute_family));
      }
    } else if (phase == frame_phase::compute) {
      VKEXEC_TRY(vkexec::memory_barrier(ctx,
        cmd,
        { .src_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          .dst_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          .src_access_ = memory_access,
          .dst_access_ = memory_access }));
    }
    for (bloom_pass const &pass : frame.passes_) {
      auto const &output = frame.bloom_.at(pass.output_index_);
      VKEXEC_TRY(transition(output.image_.handle(), color_range(), prior, VK_IMAGE_LAYOUT_GENERAL));
      bloom_params const params{ .resolution_ = { output.extent_.width, output.extent_.height },
        .inv_resolution_ = { 1.0F / static_cast<float>(output.extent_.width),
          1.0F / static_cast<float>(output.extent_.height) },
        .inv_input_resolution_ = {
          1.0F / static_cast<float>(pass.input_extent_.width), 1.0F / static_cast<float>(pass.input_extent_.height) } };
      vkexec::record_pass(cmd,
        pass.pipeline_->bind(pass.set_),
        &params,
        sizeof(params),
        vkexec::dispatch{ .x_ = (output.extent_.width + local_size - 1) / local_size,
          .y_ = (output.extent_.height + local_size - 1) / local_size,
          .z_ = 1 });
      VKEXEC_TRY(transition(
        output.image_.handle(), color_range(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    }
    if (transfer) {
      VKEXEC_TRY(handoff(frame.hdr_.color_image(0),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        VK_ACCESS_SHADER_READ_BIT,
        0,
        compute_family,
        graphics_family));
      VKEXEC_TRY(handoff(frame.bloom_.back().image_.handle(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        memory_access,
        0,
        compute_family,
        graphics_family));
    }
  }
  if (composite) {
    if (transfer) {
      VKEXEC_TRY(handoff(frame.hdr_.color_image(0),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        VK_ACCESS_SHADER_READ_BIT,
        compute_family,
        graphics_family));
      VKEXEC_TRY(handoff(frame.bloom_.back().image_.handle(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        VK_ACCESS_SHADER_READ_BIT,
        compute_family,
        graphics_family));
    } else if (phase == frame_phase::composite) {
      VKEXEC_TRY(vkexec::memory_barrier(ctx,
        cmd,
        { .src_stage_ = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          .dst_stage_ = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          .src_access_ = memory_access,
          .dst_access_ = VK_ACCESS_SHADER_READ_BIT }));
    }
    // The presenter's render pass establishes PRESENT_SRC_KHR on exit.
    frame.composite_.record_pass(
      cmd, win.render_pass(), present_frame.framebuffer_, present_frame.extent_, fullscreen_vertices);
  }
  return {};
}


}// namespace vkexec::examples::async_compute
