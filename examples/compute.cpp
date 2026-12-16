#include "example_error.hpp"
#include "native_compute.hpp"
#include "native_descriptors.hpp"
#include "native_device.hpp"
#include "native_memory.hpp"
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>

namespace {
constexpr std::size_t element_count = 10000;
constexpr float initial_velocity = 1.5F;
constexpr float timestep = 0.016F;
constexpr float damping = 0.99F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

#include "shaders/compute/sim_spirv.hpp"

struct sim_params
{
  float dt_;
  float damping_;
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make({ .validation_layers_ = true }));
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  auto positions = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, 0.0F));
  auto velocities = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, initial_velocity));

  using vkexec::examples::storage_buffer;
  std::array const bindings{ storage_buffer(positions.handle(), positions.byte_size()),
    storage_buffer(velocities.handle(), velocities.byte_size()) };
  vkexec::examples::native_compute const pipe{
    ctx.device(), sim_spirv, vkexec::examples::descriptor_types(bindings), sizeof(sim_params)
  };
  auto *const set = pipe.allocate(bindings);

  sim_params const params{ .dt_ = timestep, .damping_ = damping };

  auto work =
    stdexec::schedule(ctx.get_scheduler()) | vkexec::record([&pipe, set, params](VkCommandBuffer cmd) -> void {
      pipe.bind(cmd, set);
      vkCmdPushConstants(cmd, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
      vkCmdDispatch(cmd, (static_cast<std::uint32_t>(element_count) + local_size_x - 1) / local_size_x, 1, 1);
    })
    | vkexec::record(vkexec::examples::compute_visible_to_host);
  if (!stdexec::sync_wait(std::move(work))) { vkexec::examples::fail_check("Vulkan execution stopped"); }
  if (auto result = positions.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }
  if (auto result = velocities.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t const index : { std::size_t{ 0 }, element_count / 2, element_count - 1 }) {
    if (std::fabs(velocities.float_values()[index] - expected_v) > epsilon
        || std::fabs(positions.float_values()[index] - expected_p) > epsilon) {
      std::cerr << "mismatch at " << index << ": p=" << positions.float_values()[index]
                << " v=" << velocities.float_values()[index] << " (expected p=" << expected_p << " v=" << expected_v
                << ")\n";
      vkexec::examples::fail_check("sim result mismatch");
    }
  }

  std::cout << "vkexec sim ok: p[0]=" << positions.float_values()[0] << " v[0]=" << velocities.float_values()[0]
            << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
