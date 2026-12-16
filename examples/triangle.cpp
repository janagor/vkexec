#include "example_error.hpp"
#include "glfw_window.hpp"
#include "graphics_pipeline.hpp"
#include "triangle_shaders.hpp"

#include <stdexec/execution.hpp>
#include <vkexec/record.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <iostream>

namespace {
constexpr std::uint32_t triangle_vertices = 3;
constexpr VkClearColorValue background{ .float32 = { 0.08F, 0.09F, 0.12F, 1.0F } };

// NOLINTNEXTLINE(bugprone-exception-escape)
auto run() -> int
{
  using namespace vkexec::examples;
  glfw_window win({ .title_ = "vkexec triangle", .validation_layers_ = true });
  auto &ctx = win.ctx();
  graphics_pipeline const pipeline(
    ctx.device(), win.render_pass(), {}, vkexec::shaders::triangle_vert, vkexec::shaders::triangle_frag);

  std::cout << "vkexec triangle - close the window to exit\n";
  while (!win.should_close()) {
    win.poll_events();
    auto const image = win.acquire();
    if (!image) { continue; }
    auto const render_pass = win.render_pass();
    auto work =
      stdexec::schedule(ctx.get_scheduler())
      | vkexec::record([frame = *image, render_pass, native_pipeline = pipeline.handle()](VkCommandBuffer cmd) -> void {
          begin_color_pass(cmd, render_pass, frame.framebuffer_, frame.extent_, background);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, native_pipeline);
          set_viewport(cmd, frame.extent_);
          vkCmdDraw(cmd, triangle_vertices, 1, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
  }
  win.wait_idle();
  return 0;
}
}// namespace

auto main() -> int { return vkexec::examples::run_example(run); }
