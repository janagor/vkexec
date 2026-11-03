#include "sync_wait_helpers.hpp"
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>

#include <stdexec/execution.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
constexpr std::size_t element_count = 1024;
constexpr float initial = 1.0F;
constexpr float add = 3.0F;
constexpr float scale = 2.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

constexpr std::string_view pass_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Values { float data[]; } values;
layout(push_constant) uniform Push {
  float value;
  uint op;
} pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (pc.op == 0u) {
    values.data[i] = values.data[i] + pc.value;
  } else {
    values.data[i] = values.data[i] * pc.value;
  }
}
)";

struct pass_params
{
  float value_;
  std::uint32_t op_;
};

constexpr std::uint32_t op_add = 0;
constexpr std::uint32_t op_mul = 1;
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto ctx = vkexec::examples::sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = true }));
  auto allocator = vkexec::examples::make_vma_allocator(*ctx);
  auto values = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, initial));

  using enum vkexec::buffer_access;
  auto pipe = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(*ctx,
    pass_glsl,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite },
      .push_constant_size_ = sizeof(pass_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    },
    "pass.comp"));

  std::array<vkexec::storage_binding, 1> const buffers{ vkexec::storage_binding{
    .buffer_ = values.vk_buffer(), .byte_size_ = values.size() * sizeof(float) } };
  auto bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(pipe, buffers));

  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::compute_pass(
                 bound, pass_params{ .value_ = add, .op_ = op_add }, static_cast<std::uint32_t>(element_count))
               | vkexec::compute_pass(
                 bound, pass_params{ .value_ = scale, .op_ = op_mul }, static_cast<std::uint32_t>(element_count));
  vkexec::examples::sync_wait_graph(graph);

  float const expected = (initial + add) * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(values.data()[index] - expected) > epsilon) {
      std::cerr << "pass mismatch at " << index << ": got " << values.data()[index] << " expected " << expected << '\n';
      vkexec::examples::fail_check("pass result mismatch");
    }
  }
  std::cout << "vkexec passes ok: N=" << element_count << " result=" << values.data()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
