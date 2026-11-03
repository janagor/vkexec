#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexec/execution.hpp>
#include <string>
#include <string_view>
#include <vector>
#include <vkexec_graphics/draw_basic.hpp>
#include <vkexec_graphics/draw_layers.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_vma/gpu_buffer.hpp>
#include <vulkan/vulkan_core.h>

#include "glfw_presenter.hpp"
#include "load_gltf_mesh.hpp"
#include "sync_wait_helpers.hpp"
#include "vkexec/context.hpp"

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;

#ifndef VKEXEC_MESH_GLTF_PATH
#error "VKEXEC_MESH_GLTF_PATH must be defined by the mesh example target"
#endif

constexpr char const *gltf_path = VKEXEC_MESH_GLTF_PATH;

constexpr std::string_view mesh_vert = R"(
#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 0) out vec3 vColor;
void main() {
  gl_Position = vec4(inPosition, 1.0);
  vColor = inColor;
}
)";

constexpr std::string_view mesh_frag = R"(
#version 450
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 outColor;
void main() {
  outColor = vec4(vColor, 1.0);
}
)";
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto win = vkexec::examples::glfw_presenter::create(
    { .width_ = window_width, .height_ = window_height, .title_ = "vkexec mesh", .validation_layers_ = true });
  auto mesh_data = vkexec::examples::sync_wait_value(vkexec::examples::load_gltf_mesh(gltf_path));
  auto allocator = vkexec::examples::make_vma_allocator(win.ctx());
  auto vertices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
    vkexec::vma::gpu_buffer_create_info{
      .size_ = std::as_bytes(std::span{ mesh_data.vertices_ }).size(),
      .usage_ = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
      .memory_ = vkexec::vma::buffer_memory::host_visible,
    }));
  auto indices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
    vkexec::vma::gpu_buffer_create_info{
      .size_ = std::as_bytes(std::span{ mesh_data.indices_ }).size(),
      .usage_ = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
      .memory_ = vkexec::vma::buffer_memory::host_visible,
    }));
  std::memcpy(vertices.mapped().data(), mesh_data.vertices_.data(), vertices.mapped().size());
  std::memcpy(indices.mapped().data(), mesh_data.indices_.data(), indices.mapped().size());
  vkexec::mesh_draw const drawn{
    .vertex_buffer_ = vertices.handle(),
    .index_buffer_ = indices.handle(),
    .index_count_ = static_cast<std::uint32_t>(mesh_data.indices_.size()),
  };

  vkexec::graphics_pipeline_config const cfg{
    .depth_test_ = true,
    .use_mesh_vertices_ = true,
  };
  auto pipeline = vkexec::examples::sync_wait_value(
    vkexec::factory::make_graphics_pipeline(win.ctx(), win.render_pass(), cfg, mesh_vert, mesh_frag));

  std::cout << "vkexec indexed mesh (gltf: " << gltf_path << ") - close the window to exit\n";
  while (!win.should_close()) {
    win.poll_events();
    vkexec::examples::sync_wait_graph(
      stdexec::schedule(win.ctx().get_scheduler()) | vkexec::draw(win.target(), pipeline, drawn));
  }
  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
