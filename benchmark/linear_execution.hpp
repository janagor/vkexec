#ifndef VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#define VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#include "../test/support/command_buffer.hpp"
#include "../test/support/recording_buffer.hpp"
#include "../test/support/recording_compute.hpp"
#include "native_device.hpp"
#include <benchmark/benchmark.h>
#include <vkexec/pass.hpp>
#include <vkexec/queue_context.hpp>

#include <algorithm>
#include <cstdint>
#include <span>

namespace vkexec::bench {
inline constexpr std::uint32_t initial_value = 1;
inline constexpr std::size_t result_index = 3;

inline auto submit_native(benchmark::State &state, queue_context &ctx, VkCommandBuffer cmd) -> bool
{
  VkFence fence{ VK_NULL_HANDLE };
  VkFenceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (vkCreateFence(ctx.device(), &info, nullptr, &fence) != VK_SUCCESS) {
    state.SkipWithError("fence failed");
    return false;
  }
  VkSubmitInfo submission{};
  submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submission.commandBufferCount = 1;
  submission.pCommandBuffers = &cmd;
  VkResult result = [&]() -> VkResult {
    auto const lock = ctx.lock_queue();
    return vkQueueSubmit(ctx.queue(), 1, &submission, fence);
  }();
  if (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST) {
    // A submit that reports device loss may still put the buffer and fence in use.
    auto const waited = vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX);
    if (result == VK_SUCCESS) { result = waited; }
    if (waited != VK_SUCCESS && waited != VK_ERROR_DEVICE_LOST) {
      auto const lock = ctx.lock_queue();
      auto const retired = vkQueueWaitIdle(ctx.queue());
      if (retired != VK_SUCCESS && retired != VK_ERROR_DEVICE_LOST) { std::terminate(); }
    }
  }
  vkDestroyFence(ctx.device(), fence, nullptr);
  if (result != VK_SUCCESS) {
    state.SkipWithError("Vulkan submission or fence wait failed");
    return false;
  }
  return true;
}

template<class Record>
auto record_iteration(benchmark::State &state,
  queue_context &ctx,
  Record const &record,
  test::command_buffer &commands,
  bool manual) -> bool
{
  if (!manual) {
    auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::record(record)
                | stdexec::then([]() noexcept { return true; })
                | stdexec::upon_error([](auto const &) noexcept { return false; });
    auto result = stdexec::sync_wait(std::move(work));
    if (!result || !std::get<0>(*result)) {
      state.SkipWithError("sequence execution failed");
      return false;
    }
    return true;
  }

  if (commands.begin_recording() != VK_SUCCESS) {
    state.SkipWithError("command buffer allocation failed");
    return false;
  }
  record(commands.cmd_);
  if (vkEndCommandBuffer(commands.cmd_) != VK_SUCCESS) {
    state.SkipWithError("end recording failed");
    return false;
  }
  if (!submit_native(state, ctx, commands.cmd_)) { return false; }
  if (commands.recycle() != VK_SUCCESS) {
    state.SkipWithError("command pool reset failed");
    return false;
  }
  return true;
}

inline auto record_linear(test::recording_buffer const &buffer,
  test::compute_fixture const &compute,
  std::int64_t count,
  VkCommandBuffer cmd) -> void
{
  VkMemoryBarrier dependency{};
  dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  for (std::int64_t index = 0; index < count; ++index) {
    if (index != 0) {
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
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute.pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute.layout_, 0, 1, &compute.set_, 0, nullptr);
    vkCmdDispatch(cmd, 1, 1, 1);
  }
  {
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer.buffer_;
    barrier.size = buffer.byte_size;
    vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  }
}

inline auto compute_output_matches(std::span<std::uint32_t> words, std::int64_t count, std::uint64_t executed) -> bool
{
  auto const expected = static_cast<std::uint32_t>(initial_value + (static_cast<std::uint64_t>(count) * executed));
  bool matches = words.size() > result_index;
  std::size_t index = 0;
  for (auto const &word : words) {
    auto const observed = static_cast<std::uint32_t const volatile &>(word);
    if (observed != (index == result_index ? expected : initial_value)) { matches = false; }
    ++index;
  }
  return matches;
}

inline auto linear(benchmark::State &state, bool manual) -> void
{
  auto made = examples::native_device::make();
  if (!made) {
    state.SkipWithError("Vulkan context unavailable");
    return;
  }
  auto const queue = made->queue();
  queue_context ctx{ made->device(), queue.queue_, queue.family_ };
  constexpr auto host_memory = VkMemoryPropertyFlags{ VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT }
                               | VkMemoryPropertyFlags{ VK_MEMORY_PROPERTY_HOST_COHERENT_BIT };
  auto allocated = test::recording_buffer::make(made->physical_device(), ctx.device(), host_memory);
  if (!allocated) {
    state.SkipWithError("buffer allocation failed");
    return;
  }
  auto buffer = std::move(*allocated);
  auto pipeline = test::make_recording_compute(ctx.device(), buffer->buffer_, buffer->byte_size);
  if (!pipeline) {
    state.SkipWithError("compute pipeline failed");
    return;
  }
  auto compute = std::move(*pipeline);
  test::command_buffer commands{ ctx.device() };
  if (manual && commands.create_pool(ctx.queue_family()) != VK_SUCCESS) {
    state.SkipWithError("command pool creation failed");
    return;
  }
  void *mapped = nullptr;
  if (vkMapMemory(ctx.device(), buffer->memory_, 0, buffer->byte_size, 0, &mapped) != VK_SUCCESS) {
    state.SkipWithError("buffer map failed");
    return;
  }
  auto const words = std::span{ static_cast<std::uint32_t *>(mapped), buffer->byte_size / sizeof(std::uint32_t) };
  std::ranges::fill(words, initial_value);
  auto const count = state.range(0);
  auto record = [&](VkCommandBuffer cmd) -> void { record_linear(*buffer, *compute, count, cmd); };
  std::uint64_t executed = 0;
  bool failed = false;
  for (auto iteration : state) {
    (void)iteration;
    if (!record_iteration(state, ctx, record, commands, manual)) {
      failed = true;
      break;
    }
    ++executed;
  }

  if (!failed) {
    bool const matches = compute_output_matches(words, count, executed);
    if (!matches) { state.SkipWithError("compute output mismatch"); }
  }
  vkUnmapMemory(ctx.device(), buffer->memory_);
  state.counters.insert_or_assign("passes", static_cast<double>(count));
  state.counters.insert_or_assign("submissions", 1.0);
}
}// namespace vkexec::bench
#endif
