#include "sync_wait_helpers.hpp"

#include <vkexec/buffer.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>

#include <stdexec/execution.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
constexpr std::size_t element_count = 10000;
constexpr float initial_velocity = 1.5F;
constexpr float timestep = 0.016F;
constexpr float damping = 0.99F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

#include "shaders/compute_execution/sim_spirv.hpp"

struct sim_params
{
  float dt_;
  float damping_;
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto ctx = vkexec::examples::sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = true }));
  auto allocator = vkexec::examples::make_vma_allocator(*ctx);
  // Host-visible buffers are still convenient owning helpers; dispatch uses borrowable handles only.
  auto positions = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, 0.0F));
  auto velocities =
    vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, initial_velocity));

  using enum vkexec::buffer_access;
  auto resources_result = vkexec::create(*ctx,
    sim_spirv,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite, readwrite },
      .push_constant_size_ = sizeof(sim_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    });
  if (!resources_result) { vkexec::examples::abort_with_error(resources_result.error()); }
  auto resources = vkexec::expected_take(resources_result);

  std::array<vkexec::storage_binding, 2> const buffers{
    vkexec::storage_binding{
      .buffer_ = positions.vk_buffer(), .byte_size_ = positions.size() * sizeof(float), .binding_ = 0 },
    vkexec::storage_binding{
      .buffer_ = velocities.vk_buffer(), .byte_size_ = velocities.size() * sizeof(float), .binding_ = 1 },
  };
  auto bound_result = vkexec::bind_storage(*ctx, resources, buffers);
  if (!bound_result) { vkexec::examples::abort_with_error(bound_result.error()); }
  auto bound = vkexec::expected_take(bound_result);

  sim_params const params{ .dt_ = timestep, .damping_ = damping };

  vkexec::examples::sync_wait_graph(
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::compute_pass(resources, bound.set_, params, static_cast<std::uint32_t>(element_count)));

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t const index : { std::size_t{ 0 }, element_count / 2, element_count - 1 }) {
    if (std::fabs(velocities.data()[index] - expected_v) > epsilon
        || std::fabs(positions.data()[index] - expected_p) > epsilon) {
      std::cerr << "mismatch at " << index << ": p=" << positions.data()[index] << " v=" << velocities.data()[index]
                << " (expected p=" << expected_p << " v=" << expected_v << ")\n";
      vkexec::examples::fail_check("sim result mismatch");
    }
  }

  std::cout << "vkexec execution sim ok: p[0]=" << positions.data()[0] << " v[0]=" << velocities.data()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  vkexec::free_compute_set(*ctx, resources, bound.set_);
  vkexec::destroy(*ctx, resources);
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
