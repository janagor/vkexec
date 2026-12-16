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
constexpr std::size_t mat4_floats = 16;
constexpr std::size_t mat4_bytes = mat4_floats * sizeof(float);
constexpr std::size_t addr_offset = mat4_bytes;
constexpr std::size_t count_offset = addr_offset + sizeof(std::uint64_t);
constexpr float initial = 3.0F;
constexpr float scale = 2.0F;
constexpr float epsilon = 1.0E-4F;
constexpr std::uint32_t local_size_x = 64;
constexpr std::uint64_t placeholder_bda = 0x1111222233334444ULL;

#include "shaders/spirv/scale_spirv.hpp"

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
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make({ .validation_layers_ = true }));
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  auto input = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, initial));
  auto output = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, 0.0F));

  using vkexec::examples::storage_buffer;
  std::array const bindings{ storage_buffer(input.handle(), input.byte_size()),
    storage_buffer(output.handle(), output.byte_size()) };
  vkexec::examples::native_compute const pipe{
    ctx.device(), scale_spirv, vkexec::examples::descriptor_types(bindings), sizeof(host_push)
  };
  auto *const set = pipe.allocate(bindings);

  host_push push{};
  push.xform_.at(0) = scale;
  push.addr_ = placeholder_bda;
  push.count_ = static_cast<std::uint32_t>(element_count);

  auto graph = stdexec::schedule(ctx.get_scheduler()) | vkexec::record([&pipe, set, push](VkCommandBuffer cmd) -> void {
    pipe.bind(cmd, set);
    vkCmdPushConstants(cmd, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (static_cast<std::uint32_t>(element_count) + local_size_x - 1) / local_size_x, 1, 1);
  });
  if (!stdexec::sync_wait(std::move(graph) | vkexec::record(vkexec::examples::compute_visible_to_host))) {
    ::vkexec::examples::fail_check("Vulkan execution stopped");
  }
  if (auto result = output.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }

  float const expected = initial * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < element_count; ++index) {
    if (std::fabs(output.float_values()[index] - expected) > epsilon) {
      std::cerr << "spirv pass mismatch at " << index << ": got " << output.float_values()[index] << " expected "
                << expected << '\n';
      vkexec::examples::fail_check("spirv pass result mismatch");
    }
  }
  std::cout << "vkexec spirv pass ok: N=" << element_count << " result=" << output.float_values()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
