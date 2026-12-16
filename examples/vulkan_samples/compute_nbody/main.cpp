#include "common/shader_loader.hpp"
#include "common/smoke_frames.hpp"
#include "example_error.hpp"
#include "glfw_window.hpp"
#include "graphics_pipeline.hpp"
#include "native_compute.hpp"
#include "native_descriptors.hpp"
#include "native_memory.hpp"
#include "particle_barriers.hpp"

#include <vkexec/record.hpp>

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
  auto pos_x = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto pos_y = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto vel_x = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto vel_y = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto acc_x = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));
  auto acc_y = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(win.physical_device(), ctx.device(), particle_count, 0.0F));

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
    pos_x.float_values()[index] = position_x;
    pos_y.float_values()[index] = position_y;
    vel_x.float_values()[index] = -position_y * speed / radius;
    vel_y.float_values()[index] = position_x * speed / radius;
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  for (auto const *buffer : { &pos_x, &pos_y, &vel_x, &vel_y }) {
    if (auto flushed = buffer->flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
  }

  std::filesystem::path const shader_dir{ VKEXEC_SAMPLE_SHADER_DIR };
  auto const bind = [](auto const &buffer) -> vkexec::examples::descriptor_binding {
    return vkexec::examples::storage_buffer(buffer.handle(), buffer.byte_size());
  };
  std::array const calculate_buffers{ bind(pos_x), bind(pos_y), bind(acc_x), bind(acc_y) };
  std::array const integrate_buffers{ bind(pos_x), bind(pos_y), bind(vel_x), bind(vel_y), bind(acc_x), bind(acc_y) };
  std::array const draw_buffers{ bind(pos_x), bind(pos_y) };
  vkexec::examples::native_compute const calculate{ ctx.device(),
    vkexec::examples::load_spirv(shader_dir / "particle_calculate.comp.spv"),
    vkexec::examples::descriptor_types(calculate_buffers),
    0 };
  vkexec::examples::native_compute const integrate{ ctx.device(),
    vkexec::examples::load_spirv(shader_dir / "particle_integrate.comp.spv"),
    vkexec::examples::descriptor_types(integrate_buffers),
    sizeof(integrate_params) };
  auto *const calculate_set = calculate.allocate(calculate_buffers);
  auto *const integrate_set = integrate.allocate(integrate_buffers);

  vkexec::examples::graphics_pipeline const graphics(ctx.device(),
    win.render_pass(),
    { .topology_ = VK_PRIMITIVE_TOPOLOGY_POINT_LIST },
    vkexec::examples::load_spirv(shader_dir / "particle.vert.spv"),
    vkexec::examples::load_spirv(shader_dir / "particle.frag.spv"),
    draw_buffers);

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
      stdexec::schedule(ctx.get_scheduler()) | vkexec::record(vkexec::examples::recycle_particle_buffers)
      | vkexec::record([&calculate, calculate_set](VkCommandBuffer cmd) -> void {
          calculate.bind(cmd, calculate_set);
          vkCmdDispatch(cmd, (particle_count + local_size_x - 1) / local_size_x, 1, 1);
        })
      | vkexec::record([](VkCommandBuffer cmd) -> void {
          VkMemoryBarrier2 barrier{};
          barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
          barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
          barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
          barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
          barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
          VkDependencyInfo dependency{};
          dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
          dependency.memoryBarrierCount = 1;
          dependency.pMemoryBarriers = &barrier;
          vkCmdPipelineBarrier2(cmd, &dependency);
        })
      | vkexec::record(
        [&integrate, integrate_set, params = integrate_params{ delta_time }](VkCommandBuffer cmd) -> void {
          integrate.bind(cmd, integrate_set);
          vkCmdPushConstants(cmd, integrate.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
          vkCmdDispatch(cmd, (particle_count + local_size_x - 1) / local_size_x, 1, 1);
        })
      | vkexec::record([image = *image, pass = win.render_pass(), &graphics](VkCommandBuffer cmd) -> void {
          vkexec::examples::particles_ready_for_draw(cmd);
          VkClearColorValue const clear{ .float32 = { clear_red, clear_green, clear_blue, 1.0F } };
          vkexec::examples::begin_color_pass(cmd, pass, image.framebuffer_, image.extent_, clear);
          vkexec::examples::set_viewport(cmd, image.extent_);
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.handle());
          auto *const set = graphics.descriptors();
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.layout(), 0, 1, &set, 0, nullptr);
          vkCmdDraw(cmd, particle_count, 1, 0, 0);
          vkCmdEndRenderPass(cmd);
        });
    if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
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
