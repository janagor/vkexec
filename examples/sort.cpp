#include "sync_wait_helpers.hpp"
#include <vkexec/barrier.hpp>
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan_core.h>

#include <stdexec/execution.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

namespace {
constexpr std::size_t element_count = 256;
constexpr unsigned rng_seed = 42;
constexpr float value_max = 1000.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

#include "shaders/sort/sort_spirv.hpp"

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
    sort_spirv,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { readwrite },
      .push_constant_size_ = sizeof(sort_params),
      .specialization_ = {},
      .local_size_ = { local_size_x, 1, 1 },
    }));

  std::array<vkexec::storage_binding, 1> const buffers{ vkexec::storage_binding{
    .buffer_ = data.vk_buffer(), .byte_size_ = data.size() * sizeof(float) } };
  auto bound = vkexec::examples::sync_wait_value(vkexec::bind_storage_sender(pipe, buffers));

  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([&](VkCommandBuffer cmd) -> vkexec::status {
    for (std::size_t phase = 0; phase < element_count; ++phase) {
      if (phase != 0) { VKEXEC_TRY(vkexec::barrier::compute_to_compute(*ctx, cmd)); }
      sort_params const params{ .offset_ = static_cast<int>(phase % 2), .n_ = static_cast<int>(element_count) };
      vkexec::record_pass(cmd,
        bound.bind(),
        &params,
        sizeof(params),
        bound.pipe_->groups_for(static_cast<std::uint32_t>(element_count / 2)));
    }
    return {};
  });
  vkexec::examples::sync_wait_graph(std::move(work));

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
