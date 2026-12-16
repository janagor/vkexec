#include "../../glfw_window.hpp"
#include <stdexec/execution.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include "../../example_error.hpp"

#include <vulkan/vulkan_core.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <utility>

namespace {

constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr float clear_base = 0.35F;
constexpr float clear_amplitude = 0.25F;
constexpr float phase_step = 0.05F;
constexpr float phase_green = 2.094395102F;// 2*pi/3
constexpr float phase_blue = 4.188790205F;// 4*pi/3

auto transition_image(VkCommandBuffer cmd,
  VkImage image,
  VkImageLayout old_layout,
  VkImageLayout new_layout,
  VkPipelineStageFlags2 source_stage,
  VkPipelineStageFlags2 destination_stage,
  VkAccessFlags2 source_access,
  VkAccessFlags2 destination_access) -> void
{
  VkImageMemoryBarrier2 image_barrier{};
  image_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
  image_barrier.srcStageMask = source_stage;
  image_barrier.srcAccessMask = source_access;
  image_barrier.dstStageMask = destination_stage;
  image_barrier.dstAccessMask = destination_access;
  image_barrier.oldLayout = old_layout;
  image_barrier.newLayout = new_layout;
  image_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  image_barrier.image = image;
  image_barrier.subresourceRange = {
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1
  };
  VkDependencyInfo dependency{};
  dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dependency.imageMemoryBarrierCount = 1;
  dependency.pImageMemoryBarriers = &image_barrier;
  vkCmdPipelineBarrier2(cmd, &dependency);
}

auto record_swapchain_clear(VkCommandBuffer cmd, vkexec::examples::swapchain_image const &frame, float phase) -> void
{
  transition_image(cmd,
    frame.image_,
    VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_PIPELINE_STAGE_2_NONE,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_ACCESS_2_NONE,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

  VkRenderingAttachmentInfo color{};
  color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  color.imageView = frame.view_;
  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.clearValue.color = {
    { clear_base + (clear_amplitude * std::sin(phase)),
      clear_base + (clear_amplitude * std::sin(phase + phase_green)),
      clear_base + (clear_amplitude * std::sin(phase + phase_blue)),
      1.0F },
  };

  VkRenderingInfo rendering{};
  rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  rendering.renderArea.extent = frame.extent_;
  rendering.layerCount = 1;
  rendering.colorAttachmentCount = 1;
  rendering.pColorAttachments = &color;
  // Core entry points require Vulkan 1.3 and the dynamicRendering feature.
  vkCmdBeginRendering(cmd, &rendering);
  vkCmdEndRendering(cmd);

  transition_image(cmd,
    frame.image_,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_NONE,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_NONE);
}

auto run() -> int
{
  vkexec::examples::glfw_window win({ .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec dynamic_rendering",
    .validation_layers_ = true,
    .dynamic_rendering_ = true });
  auto &ctx = win.ctx();
  std::cout << "dynamic_rendering: close the window to exit\n";

  float phase = 0.0F;
  while (!win.should_close()) {
    win.poll_events();
    auto const image = win.acquire();
    if (!image) { continue; }
    auto work = stdexec::schedule(ctx.get_scheduler())
                | vkexec::record(
                  [image = *image, phase](VkCommandBuffer cmd) -> void { record_swapchain_clear(cmd, image, phase); });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
    phase += phase_step;
  }

  win.wait_idle();
  return 0;
}

}// namespace

auto main() -> int { return vkexec::examples::run_example(run); }
