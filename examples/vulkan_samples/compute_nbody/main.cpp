#include "common/shader_loader.hpp"
#include "common/smoke_frames.hpp"
#include "glfw_window.hpp"
#include "graphics_pipeline.hpp"
#include "particle_barriers.hpp"
#include "sync_wait_helpers.hpp"

#include <vkexec/barrier.hpp>
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <utility>

namespace {
constexpr std::uint32_t particle_count = 1024;
constexpr std::uint32_t local_size_x = 64;
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr float two_pi = 6.28318530718F;
constexpr float max_delta_seconds = 0.033F;
constexpr float fixed_delta_seconds = 1.0F / 60.0F;
constexpr float clear_red = 0.01F;
constexpr float clear_green = 0.01F;
constexpr float clear_blue = 0.03F;
constexpr unsigned rng_seed = 42;

struct integrate_params
{
  float delta_time_;
};

// NOLINTNEXTLINE(bugprone-exception-escape)
auto run(int argc, char const *const *argv) -> int
{
  auto frames = vkexec::examples::smoke_frames::parse(argc, argv);
  vkexec::examples::smoke_frames::reject_other_arguments(argc, argv);
  vkexec::examples::glfw_window win({
    .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec Vulkan Samples: Compute N-Body",
    .validation_layers_ = true,
    .shader_demote_ = true,
    .compute_on_graphics_ = true,
  });
  auto &ctx = win.ctx();
  auto allocator = vkexec::examples::make_vma_allocator(ctx);
  auto pos_x = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto pos_y = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto vel_x = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto vel_y = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto acc_x = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));
  auto acc_y = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, particle_count, 0.0F));

  // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng{ rng_seed };
  std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::uint32_t index = 0; index < particle_count; ++index) {
    float const radius = 0.12F + (0.65F * std::sqrt(uniform(rng)));
    float const angle = two_pi * uniform(rng);
    float const position_x = radius * std::cos(angle);
    float const position_y = radius * std::sin(angle);
    float const speed = 0.035F / std::sqrt(radius);
    pos_x.data()[index] = position_x;
    pos_y.data()[index] = position_y;
    vel_x.data()[index] = -position_y * speed / radius;
    vel_y.data()[index] = position_x * speed / radius;
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  std::filesystem::path const shader_dir{ VKEXEC_SAMPLE_SHADER_DIR };
  using enum vkexec::buffer_access;
  auto calculate = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(ctx,
    vkexec::examples::load_spirv(shader_dir / "particle_calculate.comp.spv"),
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readonly, readonly, writeonly, writeonly },
      .push_constant_size_ = 0,
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    }));
  auto integrate = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(ctx,
    vkexec::examples::load_spirv(shader_dir / "particle_integrate.comp.spv"),
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite, readwrite, readwrite, readwrite, readonly, readonly },
      .push_constant_size_ = sizeof(integrate_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    }));

  auto const bind = [](auto const &buffer, std::uint32_t slot) -> vkexec::storage_binding {
    return { .buffer_ = buffer.vk_buffer(), .byte_size_ = buffer.size() * sizeof(float), .binding_ = slot };
  };
  std::array<vkexec::storage_binding, 4> const calculate_buffers{
    bind(pos_x, 0),
    bind(pos_y, 1),
    bind(acc_x, 2),
    bind(acc_y, 3),
  };
  std::array<vkexec::storage_binding, 6> const integrate_buffers{
    bind(pos_x, 0),
    bind(pos_y, 1),
    bind(vel_x, 2),
    bind(vel_y, 3),
    bind(acc_x, 4),
    bind(acc_y, 5),
  };
  std::array<vkexec::storage_binding, 2> const draw_buffers{ bind(pos_x, 0), bind(pos_y, 1) };
  auto calculate_bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(calculate, calculate_buffers));
  auto integrate_bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(integrate, integrate_buffers));

  vkexec::examples::graphics_pipeline const graphics(ctx.device(),
    win.render_pass(),
    { .topology_ = VK_PRIMITIVE_TOPOLOGY_POINT_LIST },
    vkexec::examples::load_spirv(shader_dir / "particle.vert.spv"),
    vkexec::examples::load_spirv(shader_dir / "particle.frag.spv"),
    vkexec::examples::storage_resources(draw_buffers));

  auto last = std::chrono::steady_clock::now();
  std::cout << "vkexec Compute N-Body - close the window to exit\n";
  while (!win.should_close() && frames.should_continue()) {
    win.poll_events();
    auto const now = std::chrono::steady_clock::now();
    float const delta_time = frames.automated()
                               ? fixed_delta_seconds
                               : std::min(std::chrono::duration<float>(now - last).count(), max_delta_seconds);
    last = now;

    auto const image = win.acquire();
    if (!image) { continue; }
    auto work =
      stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
      | vkexec::record(vkexec::examples::recycle_particle_buffers)
      | vkexec::compute_pass(calculate_bound, particle_count) | vkexec::barrier::compute_to_compute()
      | vkexec::compute_pass(integrate_bound, integrate_params{ delta_time }, particle_count)
      | vkexec::record([image = *image, pass = win.render_pass(), &graphics](VkCommandBuffer cmd) -> void {
          vkexec::examples::particles_ready_for_draw(cmd);
          VkClearColorValue const clear{ .float32 = { clear_red, clear_green, clear_blue, 1.0F } };
          vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
          vkexec::examples::set_viewport(cmd, image.extent_);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.handle());
          VkDescriptorSet const set = graphics.descriptors();
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.layout(), 0, 1, &set, 0, nullptr);
          vkCmdDraw(cmd, particle_count, 1, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    vkexec::examples::sync_wait_graph(std::move(work));
    win.present(*image);
    frames.complete_synchronous();
  }
  win.wait_idle();
  frames.verify_complete();
  return 0;
}
}// namespace

auto main(int argc, char const *const *argv) -> int
{
  return vkexec::examples::run_example([argc, argv]() -> int { return run(argc, argv); });
}
