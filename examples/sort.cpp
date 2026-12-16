#include "example_error.hpp"
#include "native_compute.hpp"
#include "native_descriptors.hpp"
#include "native_device.hpp"
#include "native_memory.hpp"
#include <vkexec/detail/result.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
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
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make({ .validation_layers_ = true }));
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  auto data = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, 0.0F));

  // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng{ rng_seed };
  std::uniform_real_distribution<float> dist(0.0F, value_max);
  std::vector<float> expected(element_count);
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    float const value = dist(rng);
    data.float_values()[index] = value;
    expected.at(index) = value;
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  std::ranges::sort(expected);
  if (auto result = data.flush(); !result) { vkexec::examples::abort_with_error(result.error()); }

  using vkexec::examples::storage_buffer;
  std::array const bindings{ storage_buffer(data.handle(), data.byte_size()) };
  vkexec::examples::native_compute const pipe{
    ctx.device(), sort_spirv, vkexec::examples::descriptor_types(bindings), sizeof(sort_params)
  };
  auto *const set = pipe.allocate(bindings);

  auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::record([&pipe, set](VkCommandBuffer cmd) -> void {
    pipe.bind(cmd, set);
    VkMemoryBarrier dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    constexpr auto groups = (static_cast<std::uint32_t>(element_count / 2) + local_size_x - 1) / local_size_x;
    for (std::size_t phase = 0; phase < element_count; ++phase) {
      if (phase != 0) {
        vkCmdPipelineBarrier(cmd,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0,
          1,
          &dependency,
          0,
          nullptr,
          0,
          nullptr);
      }
      sort_params const params{ .offset_ = static_cast<int>(phase % 2), .n_ = static_cast<int>(element_count) };
      vkCmdPushConstants(cmd, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
      vkCmdDispatch(cmd, groups, 1, 1);
    }
  });
  if (!stdexec::sync_wait(std::move(work) | vkexec::record(vkexec::examples::compute_visible_to_host))) {
    ::vkexec::examples::fail_check("Vulkan execution stopped");
  }
  if (auto result = data.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }

  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(data.float_values()[index] - expected.at(index)) > epsilon) {
      std::cerr << "sort mismatch at " << index << ": got " << data.float_values()[index] << " expected "
                << expected.at(index) << '\n';
      vkexec::examples::fail_check("sort result mismatch");
    }
  }

  std::cout << "vkexec sort ok: N=" << element_count << " first=" << data.float_values()[0]
            << " mid=" << data.float_values()[element_count / 2] << " last=" << data.float_values()[element_count - 1]
            << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
