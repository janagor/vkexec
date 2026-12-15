#include "graphics_pipeline.hpp"
#include "particle_barriers.hpp"
#include "sync_wait_helpers.hpp"
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>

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
  auto allocator = vkexec::examples::make_vma_allocator(ctx);

  auto pos_x = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto pos_y = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto vel_x = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto vel_y = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto col_r = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto col_g = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto col_b = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto col_a = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));

  {
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::mt19937 rng{ rng_seed };
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    float *const pos_x_host = pos_x.data();
    float *const pos_y_host = pos_y.data();
    float *const vel_x_host = vel_x.data();
    float *const vel_y_host = vel_y.data();
    float *const col_r_host = col_r.data();
    float *const col_g_host = col_g.data();
    float *const col_b_host = col_b.data();
    float *const col_a_host = col_a.data();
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

  using enum vkexec::buffer_access;
  auto compute_pipe = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(ctx,
    particle_update_spirv,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite, readwrite, readwrite, readwrite },
      .push_constant_size_ = sizeof(particle_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    }));

  std::array<vkexec::storage_binding, 4> const compute_buffers{
    vkexec::storage_binding{ .buffer_ = pos_x.vk_buffer(), .byte_size_ = pos_x.size() * sizeof(float), .binding_ = 0 },
    vkexec::storage_binding{ .buffer_ = pos_y.vk_buffer(), .byte_size_ = pos_y.size() * sizeof(float), .binding_ = 1 },
    vkexec::storage_binding{ .buffer_ = vel_x.vk_buffer(), .byte_size_ = vel_x.size() * sizeof(float), .binding_ = 2 },
    vkexec::storage_binding{ .buffer_ = vel_y.vk_buffer(), .byte_size_ = vel_y.size() * sizeof(float), .binding_ = 3 },
  };
  auto compute_bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(compute_pipe, compute_buffers));

  std::array<vkexec::storage_binding, 6> const draw_buffers{
    vkexec::storage_binding{ .buffer_ = pos_x.vk_buffer(), .byte_size_ = pos_x.size() * sizeof(float), .binding_ = 0 },
    vkexec::storage_binding{ .buffer_ = pos_y.vk_buffer(), .byte_size_ = pos_y.size() * sizeof(float), .binding_ = 1 },
    vkexec::storage_binding{ .buffer_ = col_r.vk_buffer(), .byte_size_ = col_r.size() * sizeof(float), .binding_ = 2 },
    vkexec::storage_binding{ .buffer_ = col_g.vk_buffer(), .byte_size_ = col_g.size() * sizeof(float), .binding_ = 3 },
    vkexec::storage_binding{ .buffer_ = col_b.vk_buffer(), .byte_size_ = col_b.size() * sizeof(float), .binding_ = 4 },
    vkexec::storage_binding{ .buffer_ = col_a.vk_buffer(), .byte_size_ = col_a.size() * sizeof(float), .binding_ = 5 },
  };

  vkexec::examples::graphics_pipeline const gfx(ctx.device(),
    win.render_pass(),
    { .topology_ = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .alpha_blend_ = true },
    particle_vert,
    particle_frag,
    vkexec::examples::storage_resources(draw_buffers));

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
    auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
                | vkexec::record(vkexec::examples::recycle_particle_buffers)
                | vkexec::compute_pass(compute_bound, params, particle_count)
                | vkexec::record([image = *image, pass = win.render_pass(), &gfx](VkCommandBuffer cmd) -> void {
                    vkexec::examples::particles_ready_for_draw(cmd);
                    VkClearColorValue const clear{ .float32 = { clear_r, clear_g, clear_b, 1.0F } };
                    vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
                    vkexec::examples::set_viewport(cmd, image.extent_);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx.handle());
                    VkDescriptorSet const set = gfx.descriptors();
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx.layout(), 0, 1, &set, 0, nullptr);
                    vkCmdDraw(cmd, particle_count, 1, 0, 0);
                    vkCmdEndRenderPass(cmd);
                  });
    vkexec::examples::sync_wait_graph(std::move(work));
    win.present(*image);
  }

  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
