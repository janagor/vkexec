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
#include <utility>

namespace {
constexpr std::size_t element_count = 1024;
constexpr float initial = 1.0F;
constexpr float add = 3.0F;
constexpr float scale = 2.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;

#include "shaders/passes/pass_spirv.hpp"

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
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make({ .validation_layers_ = true }));
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  auto values = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, initial));

  using vkexec::examples::storage_buffer;
  std::array const bindings{ storage_buffer(values.handle(), values.byte_size()) };
  vkexec::examples::native_compute const pipe{
    ctx.device(), pass_spirv, vkexec::examples::descriptor_types(bindings), sizeof(pass_params)
  };
  auto *const set = pipe.allocate(bindings);

  auto dispatch = [&pipe, set](pass_params params) -> auto {
    return vkexec::record([&pipe, set, params](VkCommandBuffer cmd) -> void {
      pipe.bind(cmd, set);
      vkCmdPushConstants(cmd, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
      vkCmdDispatch(cmd, (static_cast<std::uint32_t>(element_count) + local_size_x - 1) / local_size_x, 1, 1);
    });
  };
  auto dependency = vkexec::record([](VkCommandBuffer cmd) -> void {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0,
      1,
      &barrier,
      0,
      nullptr,
      0,
      nullptr);
  });
  auto graph = stdexec::schedule(ctx.get_scheduler()) | dispatch(pass_params{ .value_ = add, .op_ = op_add })
               | dependency | dispatch(pass_params{ .value_ = scale, .op_ = op_mul });
  if (!stdexec::sync_wait(std::move(graph) | vkexec::record(vkexec::examples::compute_visible_to_host))) {
    ::vkexec::examples::fail_check("Vulkan execution stopped");
  }
  if (auto result = values.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }

  float const expected = (initial + add) * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(values.float_values()[index] - expected) > epsilon) {
      std::cerr << "pass mismatch at " << index << ": got " << values.float_values()[index] << " expected " << expected
                << '\n';
      vkexec::examples::fail_check("pass result mismatch");
    }
  }
  std::cout << "vkexec passes ok: N=" << element_count << " result=" << values.float_values()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
