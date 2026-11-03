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
constexpr std::size_t mat4_floats = 16;
constexpr std::size_t mat4_bytes = mat4_floats * sizeof(float);
constexpr std::size_t addr_offset = mat4_bytes;
constexpr std::size_t count_offset = addr_offset + sizeof(std::uint64_t);
constexpr float initial = 3.0F;
constexpr float scale = 2.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;
constexpr std::uint64_t placeholder_bda = 0x1111222233334444ULL;

constexpr std::string_view scale_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer In { float data[]; } src;
layout(set = 0, binding = 1) writeonly buffer Out { float data[]; } dst;
layout(push_constant) uniform Push {
  mat4 xform;
  uvec2 addr;
  uint count;
} pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) return;
  dst.data[i] = src.data[i] * pc.xform[0][0];
}
)";

/// Host POD matching the GLSL push block
struct host_push
{
  std::array<float, mat4_floats> xform_{};
  std::uint64_t addr_{};
  std::uint32_t count_{};
};
static_assert(offsetof(host_push, addr_) == addr_offset);
static_assert(offsetof(host_push, count_) == count_offset);
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto ctx = vkexec::examples::sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = true }));
  auto allocator = vkexec::examples::make_vma_allocator(*ctx);
  auto input = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, initial));
  auto output = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, 0.0F));

  using enum vkexec::buffer_access;
  auto pipe = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(*ctx,
    scale_glsl,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readonly, writeonly },
      .push_constant_size_ = sizeof(host_push),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    },
    "scale.comp"));

  std::array<vkexec::storage_binding, 2> const buffers{
    vkexec::storage_binding{ .buffer_ = input.vk_buffer(), .byte_size_ = input.size() * sizeof(float), .binding_ = 0 },
    vkexec::storage_binding{
      .buffer_ = output.vk_buffer(), .byte_size_ = output.size() * sizeof(float), .binding_ = 1 },
  };
  auto bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(pipe, buffers));

  host_push push{};
  push.xform_.at(0) = scale;
  push.addr_ = placeholder_bda;
  push.count_ = static_cast<std::uint32_t>(element_count);

  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::compute_pass(bound, push, static_cast<std::uint32_t>(element_count));
  vkexec::examples::sync_wait_graph(graph);

  float const expected = initial * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(output.data()[index] - expected) > epsilon) {
      std::cerr << "spirv pass mismatch at " << index << ": got " << output.data()[index] << " expected " << expected
                << '\n';
      vkexec::examples::fail_check("spirv pass result mismatch");
    }
  }
  std::cout << "vkexec spirv pass ok: N=" << element_count << " result=" << output.data()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
