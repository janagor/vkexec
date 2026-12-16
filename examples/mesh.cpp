#include "graphics_pipeline.hpp"
#include "native_memory.hpp"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexec/execution.hpp>
#include <string>
#include <vector>
#include <vkexec/record.hpp>
#include <vulkan/vulkan_core.h>

#include "example_error.hpp"
#include "glfw_window.hpp"
#include "load_gltf_mesh.hpp"
#include "vkexec/queue_context.hpp"

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;

#ifndef VKEXEC_MESH_GLTF_PATH
#error "VKEXEC_MESH_GLTF_PATH must be defined by the mesh example target"
#endif

constexpr char const *gltf_path = VKEXEC_MESH_GLTF_PATH;

#include "shaders/mesh/mesh_vert.hpp"

#include "shaders/mesh/mesh_frag.hpp"
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  vkexec::examples::glfw_window win({ .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec mesh",
    .validation_layers_ = true,
    .depth_ = true });
  auto mesh_data = vkexec::examples::require_value(vkexec::examples::load_gltf_mesh(gltf_path));

  auto vertices = vkexec::examples::require_value(vkexec::examples::allocated_buffer::make(win.physical_device(),
    win.ctx().device(),
    std::as_bytes(std::span{ mesh_data.vertices_ }).size(),
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
  auto indices = vkexec::examples::require_value(vkexec::examples::allocated_buffer::make(win.physical_device(),
    win.ctx().device(),
    std::as_bytes(std::span{ mesh_data.indices_ }).size(),
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
  std::memcpy(vertices.mapped().data(), mesh_data.vertices_.data(), vertices.mapped().size());
  std::memcpy(indices.mapped().data(), mesh_data.indices_.data(), indices.mapped().size());
  if (auto flushed = vertices.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
  if (auto flushed = indices.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }

  auto &ctx = win.ctx();
  vkexec::examples::graphics_pipeline const pipeline(
    ctx.device(), win.render_pass(), { .depth_test_ = true, .mesh_vertices_ = true }, mesh_vert, mesh_frag);

  std::cout << "vkexec indexed mesh (gltf: " << gltf_path << ") - close the window to exit\n";
  while (!win.should_close()) {
    win.poll_events();
    auto const image = win.acquire();
    if (!image) { continue; }
    auto work =
      stdexec::schedule(ctx.get_scheduler())
      | vkexec::record([image = *image,
                         pass = win.render_pass(),
                         handle = pipeline.handle(),
                         vertex = vertices.handle(),
                         index = indices.handle(),
                         count = static_cast<std::uint32_t>(mesh_data.indices_.size())](VkCommandBuffer cmd) -> void {
          VkClearColorValue const clear{ .float32 = { 0.08F, 0.09F, 0.12F, 1.0F } };
          vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
          vkexec::examples::set_viewport(cmd, image.extent_);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, handle);
          VkDeviceSize const offset = 0;
          vkCmdBindVertexBuffers(cmd, 0, 1, &vertex, &offset);
          vkCmdBindIndexBuffer(cmd, index, 0, VK_INDEX_TYPE_UINT32);
          vkCmdDrawIndexed(cmd, count, 1, 0, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
  }
  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
