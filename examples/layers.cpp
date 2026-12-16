#include "graphics_pipeline.hpp"
#include <cstdint>
#include <iostream>
#include <stdexec/execution.hpp>
#include <vkexec/record.hpp>

#include "example_error.hpp"
#include "glfw_window.hpp"
#include "vkexec/queue_context.hpp"

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr std::uint32_t fullscreen_vertices = 3;
constexpr std::uint32_t foreground_vertices = 3;
constexpr float clear_r = 0.05F;
constexpr float clear_g = 0.05F;
constexpr float clear_b = 0.08F;

#include "shaders/layers/background_vert.hpp"

#include "shaders/layers/gradient_frag.hpp"

#include "shaders/layers/foreground_vert.hpp"

#include "shaders/layers/tinted_frag.hpp"
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  vkexec::examples::glfw_window win(
    { .width_ = window_width, .height_ = window_height, .title_ = "vkexec layers", .validation_layers_ = true });

  auto &ctx = win.ctx();
  vkexec::examples::graphics_pipeline const background(
    ctx.device(), win.render_pass(), {}, background_vert, gradient_frag);
  vkexec::examples::graphics_pipeline const foreground(
    ctx.device(), win.render_pass(), { .alpha_blend_ = true }, foreground_vert, tinted_frag);

  std::cout << "vkexec layers (two graphics pipelines) - close the window to exit\n";
  while (!win.should_close()) {
    win.poll_events();
    auto const image = win.acquire();
    if (!image) { continue; }
    auto work =
      stdexec::schedule(ctx.get_scheduler())
      | vkexec::record(
        [image = *image, pass = win.render_pass(), background = background.handle(), foreground = foreground.handle()](
          VkCommandBuffer cmd) -> void {
          VkClearColorValue const clear{ .float32 = { clear_r, clear_g, clear_b, 1.0F } };
          vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
          vkexec::examples::set_viewport(cmd, image.extent_);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, background);
          vkCmdDraw(cmd, fullscreen_vertices, 1, 0, 0);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, foreground);
          vkCmdDraw(cmd, foreground_vertices, 1, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
  }

  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
