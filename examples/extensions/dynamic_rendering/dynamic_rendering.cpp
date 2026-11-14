#include "../../glfw_presenter.hpp"
#include <vkexec/barrier.hpp>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/dynamic_rendering.hpp>
#include <vkexec_features/feature.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_graphics/swapchain.hpp>

#include "../../sync_wait_helpers.hpp"

#include <vulkan/vulkan_core.h>

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr float clear_base = 0.35F;
constexpr float clear_amplitude = 0.25F;
constexpr float phase_step = 0.05F;
constexpr float phase_green = 2.094395102F;// 2*pi/3
constexpr float phase_blue = 4.188790205F;// 4*pi/3

// Vulkan 1.3 sample. Core vkCmdBeginRendering requires this API version.
// Vulkan 1.2 uses vkCmdBeginRenderingKHR / vkCmdEndRenderingKHR.
auto make_requirements() -> vkexec::vulkan_requirements
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 3;
  vkexec::feat::configure<vkexec::feat::dynamic_rendering>(requirements);
  return requirements;
}

auto record_swapchain_clear(vkexec::context &ctx,
  vkexec::owned::swapchain const &chain,
  VkCommandBuffer cmd,
  vkexec::frame const &frame,
  float phase) -> vkexec::status
{
  if (frame.image_index_ >= chain.images().size()) {
    return vkexec::fail(vkexec::errc::out_of_range, "swapchain image index out of range");
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
  VkImage image = chain.images()[frame.image_index_];
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
  VkImageView view = chain.image_views()[frame.image_index_];

  VKEXEC_TRY(vkexec::image_barrier(ctx,
    cmd,
    {
      .image_ = image,
      .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
      .new_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .src_stage_ = 0,
      .dst_stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .src_access_ = 0,
      .dst_access_ = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    }));

  VkRenderingAttachmentInfo color{};
  color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  color.imageView = view;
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
  // Core Vulkan 1.3 commands. `make_requirements` requests API 1.3.
  vkCmdBeginRendering(cmd, &rendering);
  vkCmdEndRendering(cmd);

  VKEXEC_TRY(vkexec::image_barrier(ctx,
    cmd,
    {
      .image_ = image,
      .old_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .new_layout_ = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      .src_stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dst_stage_ = 0,
      .src_access_ = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dst_access_ = 0,
    }));
  return {};
}

auto run() -> int
{
  auto win = vkexec::examples::glfw_presenter::create({ .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec dynamic_rendering",
    .requirements_ = make_requirements() });
  if (win.ctx().api_version() < VK_API_VERSION_1_3) {
    vkexec::examples::fail_check("dynamic_rendering sample records vkCmdBeginRendering and requires Vulkan 1.3");
  }

  std::cout << "dynamic_rendering: close the window to exit\n";

  float phase = 0.0F;
  while (!win.should_close()) {
    win.poll_events();

    auto frame_result = win.begin_frame();
    if (!frame_result) { vkexec::examples::abort_with_error(frame_result.error()); }
    if (!frame_result->has_value()) { continue; }

    vkexec::frame const frame = **frame_result;
    vkexec::owned::swapchain const *const chain = win.borrowed_swapchain();
    if (chain == nullptr) {
      vkexec::examples::fail_check("window has no swapchain");
      return 1;
    }

    if (auto recorded = record_swapchain_clear(win.ctx(), *chain, frame.command_buffer_, frame, phase); !recorded) {
      vkexec::examples::abort_with_error(recorded.error());
    }
    if (auto fence = win.end_frame(frame); !fence) { vkexec::examples::abort_with_error(fence.error()); }

    phase += phase_step;
  }

  win.wait_idle();
  return 0;
}

}// namespace

auto main() -> int { return vkexec::examples::run_example(run); }
