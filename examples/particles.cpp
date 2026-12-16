#include "example_error.hpp"
#include "graphics_pipeline.hpp"
#include "native_compute.hpp"
#include "native_descriptors.hpp"
#include "native_memory.hpp"
#include "particle_barriers.hpp"
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include "glfw_window.hpp"
#include <stdexec/execution.hpp>

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>

namespace {
constexpr std::uint32_t particle_count = 8192;
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr float aspect = static_cast<float>(window_height) / static_cast<float>(window_width);
constexpr float spawn_radius = 0.25F;
constexpr float two_pi = 6.28318530718F;
constexpr float epsilon = 1.0E-6F;
constexpr float initial_speed = 0.25F;
constexpr float max_delta_seconds = 0.05F;
constexpr float clear_r = 0.02F;
constexpr float clear_g = 0.02F;
constexpr float clear_b = 0.05F;
constexpr unsigned rng_seed = 42;
constexpr std::uint32_t local_size_x = 64;

#include "shaders/particles/particle_update_spirv.hpp"

#include "shaders/particles/particle_vert.hpp"

#include "shaders/particles/particle_frag.hpp"

struct particle_params
{
  float delta_time_;
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  vkexec::examples::glfw_window win({ .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec particles",
    .validation_layers_ = true,
    .compute_on_graphics_ = true });
  auto &ctx = win.ctx();

  auto pos_x = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto pos_y = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto vel_x = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto vel_y = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto col_r = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto col_g = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto col_b = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto col_a = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));

  {
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::mt19937 rng{ rng_seed };
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    float *const pos_x_host = pos_x.float_values().data();
    float *const pos_y_host = pos_y.float_values().data();
    float *const vel_x_host = vel_x.float_values().data();
    float *const vel_y_host = vel_y.float_values().data();
    float *const col_r_host = col_r.float_values().data();
    float *const col_g_host = col_g.float_values().data();
    float *const col_b_host = col_b.float_values().data();
    float *const col_a_host = col_a.float_values().data();
    for (std::uint32_t index = 0; index < particle_count; ++index) {
      float const radius = spawn_radius * std::sqrt(dist(rng));
      float const theta = dist(rng) * two_pi;
      float const spawn_x = radius * std::cos(theta) * aspect;
      float const spawn_y = radius * std::sin(theta);
      float const length = std::sqrt((spawn_x * spawn_x) + (spawn_y * spawn_y)) + epsilon;
      pos_x_host[index] = spawn_x;
      pos_y_host[index] = spawn_y;
      vel_x_host[index] = (spawn_x / length) * initial_speed;
      vel_y_host[index] = (spawn_y / length) * initial_speed;
      col_r_host[index] = dist(rng);
      col_g_host[index] = dist(rng);
      col_b_host[index] = dist(rng);
      col_a_host[index] = 1.0F;
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  }

  for (auto const *buffer : { &pos_x, &pos_y, &vel_x, &vel_y, &col_r, &col_g, &col_b, &col_a }) {
    if (auto flushed = buffer->flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
  }

  using vkexec::examples::storage_buffer;
  std::array const bindings{
    storage_buffer(pos_x.handle(), pos_x.byte_size()),
    storage_buffer(pos_y.handle(), pos_y.byte_size()),
    storage_buffer(vel_x.handle(), vel_x.byte_size()),
    storage_buffer(vel_y.handle(), vel_y.byte_size()),
  };
  vkexec::examples::native_compute const compute_pipe{
    ctx.device(), particle_update_spirv, vkexec::examples::descriptor_types(bindings), sizeof(particle_params)
  };
  auto *const compute_set = compute_pipe.allocate(bindings);

  std::array const draw_buffers{
    storage_buffer(pos_x.handle(), pos_x.byte_size()),
    storage_buffer(pos_y.handle(), pos_y.byte_size()),
    storage_buffer(col_r.handle(), col_r.byte_size()),
    storage_buffer(col_g.handle(), col_g.byte_size()),
    storage_buffer(col_b.handle(), col_b.byte_size()),
    storage_buffer(col_a.handle(), col_a.byte_size()),
  };

  vkexec::examples::graphics_pipeline const gfx(ctx.device(),
    win.render_pass(),
    { .topology_ = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .alpha_blend_ = true },
    particle_vert,
    particle_frag,
    draw_buffers);

  auto last = std::chrono::steady_clock::now();
  std::cout << "vkexec particles (compute update + point sprites) - close the window to exit\n";

  while (!win.should_close()) {
    win.poll_events();

    auto const now = std::chrono::steady_clock::now();
    float delta_time = std::chrono::duration<float>(now - last).count();
    last = now;
    delta_time = std::min(delta_time, max_delta_seconds);
    particle_params const params{ delta_time };

    auto const image = win.acquire();
    if (!image) { continue; }
    auto work =
      stdexec::schedule(ctx.get_scheduler()) | vkexec::record(vkexec::examples::recycle_particle_buffers)
      | vkexec::record([&compute_pipe, compute_set, params](VkCommandBuffer cmd) -> void {
          compute_pipe.bind(cmd, compute_set);
          vkCmdPushConstants(cmd, compute_pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
          vkCmdDispatch(cmd, (particle_count + local_size_x - 1) / local_size_x, 1, 1);
        })
      | vkexec::record([image = *image, pass = win.render_pass(), &gfx](VkCommandBuffer cmd) -> void {
          vkexec::examples::particles_ready_for_draw(cmd);
          VkClearColorValue const clear{ .float32 = { clear_r, clear_g, clear_b, 1.0F } };
          vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
          vkexec::examples::set_viewport(cmd, image.extent_);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx.handle());
          auto *const set = gfx.descriptors();
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx.layout(), 0, 1, &set, 0, nullptr);
          vkCmdDraw(cmd, particle_count, 1, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(*image);
  }

  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
