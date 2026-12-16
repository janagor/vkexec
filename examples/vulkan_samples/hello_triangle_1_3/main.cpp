#include "graphics_pipeline.hpp"
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexec/execution.hpp>
#include <vkexec/record.hpp>

#include "common/shader_loader.hpp"
#include "common/smoke_frames.hpp"
#include "example_error.hpp"
#include "glfw_window.hpp"
#include "vkexec/queue_context.hpp"

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr std::uint32_t triangle_vertices = 3;

// NOLINTNEXTLINE(bugprone-exception-escape)
auto run(int argc, char const *const *argv) -> int
{
  auto frames = vkexec::examples::smoke_frames::parse(argc, argv);
  vkexec::examples::smoke_frames::reject_other_arguments(argc, argv);
  vkexec::examples::glfw_window win({
    .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec Vulkan Samples: Hello Triangle",
    .validation_layers_ = true,
  });

  std::filesystem::path const shader_dir{ VKEXEC_SAMPLE_SHADER_DIR };
  auto const vertex_shader = vkexec::examples::load_spirv(shader_dir / "triangle.vert.spv");
  auto const fragment_shader = vkexec::examples::load_spirv(shader_dir / "triangle.frag.spv");
  auto &ctx = win.ctx();
  vkexec::examples::graphics_pipeline const pipeline(
    ctx.device(), win.render_pass(), {}, vertex_shader, fragment_shader);

  std::cout << "vkexec Hello Triangle - close the window to exit\n";
  while (!win.should_close() && frames.should_continue()) {
    win.poll_events();
    auto const image = win.acquire();
    if (!image) { continue; }
    auto work = stdexec::schedule(ctx.get_scheduler())
                | vkexec::record(
                  [image = *image, pass = win.render_pass(), handle = pipeline.handle()](VkCommandBuffer cmd) -> void {
                    VkClearColorValue const clear{ .float32 = { 0.08F, 0.09F, 0.12F, 1.0F } };
                    vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, handle);
                    vkexec::examples::set_viewport(cmd, image.extent_);
                    vkCmdDraw(cmd, triangle_vertices, 1, 0, 0);
                    vkCmdEndRenderPass(cmd);
                  });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
    frames.complete_synchronous();
  }
  win.wait_idle();
  frames.mark_all_drained();
  frames.verify_complete();
  return 0;
}
}// namespace

auto main(int argc, char const *const *argv) -> int
{
  return vkexec::examples::run_example([argc, argv]() -> int { return run(argc, argv); });
}
