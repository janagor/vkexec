#include "sync_wait_helpers.hpp"
#include <vkexec/barrier.hpp>
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>

#include <stdexec/execution.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr std::size_t element_count = 256;
constexpr unsigned rng_seed = 42;
constexpr float value_max = 1000.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

constexpr std::string_view sort_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Data { float data[]; } data_buf;
layout(push_constant) uniform Push {
  int offset;
  int n;
} pc;
void main() {
  uint idx = gl_GlobalInvocationID.x;
  int left = int(2 * idx) + pc.offset;
  int right = left + 1;
  if (right < pc.n) {
    float left_value = data_buf.data[left];
    float right_value = data_buf.data[right];
    if (left_value > right_value) {
      data_buf.data[left] = right_value;
      data_buf.data[right] = left_value;
    }
  }
}
)";

struct sort_params
{
  int offset_;
  int n_;
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto ctx = vkexec::examples::sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = true }));
  auto allocator = vkexec::examples::make_vma_allocator(*ctx);
  auto data = vkexec::examples::sync_wait_value(vkexec::factory::make_buffer(allocator, element_count, 0.0F));

  // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng{ rng_seed };
  std::uniform_real_distribution<float> dist(0.0F, value_max);
  std::vector<float> expected(element_count);
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    float const value = dist(rng);
    data.data()[index] = value;
    expected.at(index) = value;
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  std::ranges::sort(expected);

  using enum vkexec::buffer_access;
  auto pipe = vkexec::examples::sync_wait_value(vkexec::factory::make_compute_pipeline(*ctx,
    sort_glsl,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite },
      .push_constant_size_ = sizeof(sort_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    },
    "sort.comp"));

  std::array<vkexec::storage_binding, 1> const buffers{ vkexec::storage_binding{
    .buffer_ = data.vk_buffer(), .byte_size_ = data.size() * sizeof(float) } };
  auto bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(pipe, buffers));

  auto make_phase = [&](std::size_t phase) -> auto {
    sort_params const params{ .offset_ = static_cast<int>(phase % 2), .n_ = static_cast<int>(element_count) };
    return vkexec::compute_pass(bound, params, static_cast<std::uint32_t>(element_count / 2));
  };

  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.reserve((2 * element_count) - 1);
  graph_builder.append(make_phase(0));

  for (std::size_t phase = 1; phase < element_count; ++phase) {
    graph_builder.append(vkexec::barrier::compute_to_compute());
    graph_builder.append(make_phase(phase));
  }

  auto graph = std::move(graph_builder).build();
  vkexec::examples::sync_wait_graph(std::move(graph));

  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(data.data()[index] - expected.at(index)) > epsilon) {
      std::cerr << "sort mismatch at " << index << ": got " << data.data()[index] << " expected " << expected.at(index)
                << '\n';
      vkexec::examples::fail_check("sort result mismatch");
    }
  }

  std::cout << "vkexec sort ok: N=" << element_count << " first=" << data.data()[0]
            << " mid=" << data.data()[element_count / 2] << " last=" << data.data()[element_count - 1] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
