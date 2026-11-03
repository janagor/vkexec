#include "sync_wait_helpers.hpp"

#include <vkexec/context.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>
#include <vkexec/tensor.hpp>
#include <vkexec/tensor_pass.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/feature.hpp>

#include <stdexec/execution.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <utility>

namespace {
constexpr std::size_t element_count = 10000;
constexpr float initial_velocity = 1.5F;
constexpr float timestep = 0.016F;
constexpr float damping = 0.99F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

constexpr std::string_view sim_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Positions { float data[]; } positions;
layout(set = 0, binding = 1) buffer Velocities { float data[]; } velocities;
layout(push_constant) uniform Push {
  float dt;
  float damping;
} pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  float velocity = velocities.data[i];
  float position = positions.data[i];
  velocity = velocity * pc.damping;
  position = position + velocity * pc.dt;
  positions.data[i] = position;
  velocities.data[i] = velocity;
}
)";

struct sim_params
{
  float dt_;
  float damping_;
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 2;
  vkexec::feat::configure<vkexec::feat::buffer_device_address>(requirements);
  auto ctx = vkexec::examples::sync_wait_value(
    vkexec::factory::make_context({ .validation_layers_ = true, .requirements_ = std::move(requirements) }));
  auto allocator = vkexec::examples::make_vma_allocator(*ctx);
  auto positions = vkexec::examples::sync_wait_value(vkexec::factory::make_tensor(allocator, element_count, 0.0F));
  auto velocities =
    vkexec::examples::sync_wait_value(vkexec::factory::make_tensor(allocator, element_count, initial_velocity));

  using enum vkexec::buffer_access;
  auto resources_result = vkexec::create(*ctx,
    sim_glsl,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite, readwrite },
      .push_constant_size_ = sizeof(sim_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    },
    "tensor_sim.comp");
  if (!resources_result) { vkexec::examples::abort_with_error(resources_result.error()); }
  auto resources = vkexec::expected_take(resources_result);

  std::array const bindings{
    positions.storage_binding(0),
    velocities.storage_binding(1),
  };
  auto bound_result = vkexec::bind_storage(*ctx, resources, bindings);
  if (!bound_result) { vkexec::examples::abort_with_error(bound_result.error()); }
  auto bound = vkexec::expected_take(bound_result);

  sim_params const params{ .dt_ = timestep, .damping_ = damping };

  // Upload -> dispatch -> download on the existing pass graph.
  vkexec::examples::sync_wait_graph(
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::tensor_pass(
      resources, bound.set_, params, static_cast<std::uint32_t>(element_count), positions, velocities));

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t const index : { std::size_t{ 0 }, element_count / 2, element_count - 1 }) {
    if (std::fabs(velocities.data()[index] - expected_v) > epsilon
        || std::fabs(positions.data()[index] - expected_p) > epsilon) {
      std::cerr << "mismatch at " << index << ": p=" << positions.data()[index] << " v=" << velocities.data()[index]
                << " (expected p=" << expected_p << " v=" << expected_v << ")\n";
      vkexec::examples::fail_check("tensor sim result mismatch");
    }
  }

  std::cout << "vkexec tensor_sim ok: p[0]=" << positions.data()[0] << " v[0]=" << velocities.data()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  vkexec::free_compute_set(*ctx, resources, bound.set_);
  vkexec::destroy(*ctx, resources);
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
