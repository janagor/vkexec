#include "example_error.hpp"
#include "native_compute.hpp"
#include "native_descriptors.hpp"
#include "native_device.hpp"
#include "native_memory.hpp"

#include <vkexec/pass.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec_profiling/chrome_trace.hpp>
#include <vkexec_profiling/profile_event.hpp>
#include <vkexec_profiling/profiled.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr std::uint32_t element_count = 1'024;
constexpr std::uint32_t local_size = 64;
constexpr float initial_value = 1.0F;
constexpr float first_add = 2.0F;
constexpr float second_add = 3.0F;
constexpr double nanoseconds_per_millisecond = 1'000'000.0;
#include "shaders/gpu_profiling/shader.hpp"

struct parameters
{
  float addend_;
};

auto run() -> int
{
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make());
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  auto values = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, initial_value));
  std::array const bindings{ vkexec::examples::storage_buffer(values.handle(), values.byte_size()) };
  vkexec::examples::native_compute const pipe{
    ctx.device(), shader, vkexec::examples::descriptor_types(bindings), sizeof(parameters)
  };
  auto *const set = pipe.allocate(bindings);
  auto profiler = vkexec::profiling::profiler::create(device.physical_device(), device.device());
  if (!profiler) {
    std::cerr << "profiler initialization failed\n";
    return 1;
  }

  auto dispatch = [&pipe, set](parameters params) -> auto {
    return vkexec::record([&pipe, set, params](VkCommandBuffer cmd) -> void {
      pipe.bind(cmd, set);
      vkCmdPushConstants(cmd, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
      vkCmdDispatch(cmd, (element_count + local_size - 1) / local_size, 1, 1);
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
  auto graph = stdexec::schedule(ctx.get_scheduler())
               | vkexec::profiling::profiled(*profiler, "first-add", dispatch(parameters{ first_add })) | dependency
               | vkexec::profiling::profiled(*profiler, "second-add", dispatch(parameters{ second_add }));
  if (!stdexec::sync_wait(std::move(graph) | vkexec::record(vkexec::examples::compute_visible_to_host))) {
    ::vkexec::examples::fail_check("Vulkan execution stopped");
  }
  if (auto result = values.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }
  constexpr std::array<std::uint32_t, 3> check_indices{ 0, element_count / 2, element_count - 1 };
  constexpr auto expected_value = initial_value + first_add + second_add;
  for (auto const index : check_indices) {
    if (values.float_values().subspan(index, 1).front() != expected_value) {
      vkexec::examples::fail_check("profiled compute result mismatch");
    }
  }

  auto const events = profiler->take_completed();
  constexpr std::size_t expected_events = 2;
  if (events.size() != expected_events) { vkexec::examples::fail_check("missing profiling events"); }
  for (auto const &event : events) {
    if (event.status_ != vkexec::profiling::sample_status::valid) {
      vkexec::examples::fail_check("GPU timestamp sample is unavailable");
    }
    std::cout << event.name_ << ": " << event.duration_ns_ / nanoseconds_per_millisecond << " ms\n";
  }
  auto submissions = std::map<std::uint64_t, std::vector<vkexec::profiling::profile_event>>{};
  for (auto const &event : events) { submissions.try_emplace(event.submission_id_).first->second.push_back(event); }
  for (auto const &[submission_id, samples] : submissions) {
    auto const filename = "gpu-trace-" + std::to_string(submission_id) + ".json";
    auto output = std::ofstream(filename);
    auto exported = vkexec::profiling::write_chrome_trace(output, samples);
    if (!exported) {
      std::cerr << "trace export failed: " << exported.error().message() << '\n';
      return 1;
    }
    std::cout << "wrote " << filename << '\n';
  }
  return 0;
}
}// namespace

auto main() -> int { return vkexec::examples::run_example(run); }
