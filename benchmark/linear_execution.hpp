#include "native_device.hpp"
#ifndef VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#define VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#include "../test/support/recording_buffer.hpp"
#include "../test/support/recording_compute.hpp"
#include <benchmark/benchmark.h>
#include <vkexec/queue_context.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/recorded_sequence.hpp>
#include <vkexec/sync_wait.hpp>

#include <algorithm>
#include <cstdint>
#include <span>

namespace vkexec::bench {
inline constexpr std::uint32_t initial_value = 1;
inline constexpr std::size_t result_index = 3;

//! Retires an external recording on every exit. Submitted work is completed after the caller has
//! waited for GPU retirement; unsubmitted work is reset and abandoned.
struct external_recording
{
  recorded_sequence sequence_;
  VkCommandBuffer command_{ VK_NULL_HANDLE };
  bool live_{ false };
  bool submitted_{ false };

  external_recording() = default;
  ~external_recording() { retire(); }

  external_recording(external_recording const &) = delete;
  auto operator=(external_recording const &) -> external_recording & = delete;
  external_recording(external_recording &&) = delete;
  auto operator=(external_recording &&) -> external_recording & = delete;

  auto retire() noexcept -> void
  {
    if (!live_) { return; }
    live_ = false;
    if (submitted_) {
      (void)sequence_.complete();
      return;
    }
    if (command_ != VK_NULL_HANDLE) { (void)vkResetCommandBuffer(command_, 0); }
    (void)sequence_.abandon();
  }
};

inline auto submit_external(benchmark::State &state,
  queue_context &ctx,
  detail::submit_scope &scope,
  external_recording &retained) -> bool
{
  VkFence fence{ VK_NULL_HANDLE };
  VkFenceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (vkCreateFence(ctx.device(), &info, nullptr, &fence) != VK_SUCCESS) {
    retained.retire();
    state.SkipWithError("fence failed");
    return false;
  }
  VkSubmitInfo submission{};
  submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submission.commandBufferCount = 1;
  submission.pCommandBuffers = &scope.cmd_;
  VkResult result = [&]() -> VkResult {
    auto const lock = ctx.lock_queue();
    return vkQueueSubmit(ctx.queue(), 1, &submission, fence);
  }();
  if (result != VK_SUCCESS) {
    (void)vkDeviceWaitIdle(ctx.device());
    vkDestroyFence(ctx.device(), fence, nullptr);
    retained.retire();
    state.SkipWithError("submission failed");
    return false;
  }
  if (retained.live_ && !retained.sequence_.mark_submitted()) {
    (void)vkDeviceWaitIdle(ctx.device());
    vkDestroyFence(ctx.device(), fence, nullptr);
    retained.retire();
    state.SkipWithError("mark_submitted failed");
    return false;
  }
  retained.submitted_ = retained.live_;
  result = vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX);
  if (result != VK_SUCCESS) { (void)vkDeviceWaitIdle(ctx.device()); }
  vkDestroyFence(ctx.device(), fence, nullptr);
  if (retained.live_) {
    auto completed = retained.sequence_.complete();
    retained.live_ = false;
    if (!completed || result != VK_SUCCESS) {
      state.SkipWithError(result != VK_SUCCESS ? "fence wait failed" : "recording completion failed");
      return false;
    }
  } else if (result != VK_SUCCESS) {
    state.SkipWithError("fence wait failed");
    return false;
  }
  return true;
}

enum class iteration_result : std::uint8_t { failed, recorded, submitted };

template<class Record>
auto record_iteration(benchmark::State &state, queue_context &ctx, Record const &record, bool manual, bool submit)
  -> iteration_result
{
  // Library submission retires its own sequence. record_into recordings are retired below.
  if (submit && !manual) {
    auto result = try_sync_wait(stdexec::schedule(ctx.get_scheduler()) | vkexec::record(record));
    if (!result.has_value()) {
      state.SkipWithError("sequence execution failed");
      return iteration_result::failed;
    }
    return iteration_result::submitted;
  }

  auto opened = detail::submit_scope::open(ctx);
  if (!opened) {
    state.SkipWithError("command buffer allocation failed");
    return iteration_result::failed;
  }
  auto scope = expected_take(opened);
  external_recording retained;
  if (manual) {
    record(scope.cmd_);
  } else {
    auto result = record_into(ctx,
      scope.cmd_,
      stdexec::schedule(ctx.get_scheduler()) | vkexec::record(record),
      { detail::context_access::queue_info(ctx) });
    if (!result) {
      state.SkipWithError("record_into failed");
      return iteration_result::failed;
    }
    retained.sequence_ = expected_take(result);
    retained.command_ = scope.cmd_;
    retained.live_ = true;
  }
  if (!scope.end_recording()) {
    retained.retire();
    state.SkipWithError("end recording failed");
    return iteration_result::failed;
  }
  if (!submit) {
    // Reset exactly once: external recordings reset inside retire(); manual Vulkan resets here.
    if (retained.live_) {
      retained.retire();
    } else if (vkResetCommandBuffer(scope.cmd_, 0) != VK_SUCCESS) {
      state.SkipWithError("command buffer reset failed");
      return iteration_result::failed;
    }
    return iteration_result::recorded;
  }

  return submit_external(state, ctx, scope, retained) ? iteration_result::submitted : iteration_result::failed;
}

inline auto record_linear(test::recording_buffer const &buffer,
  test::compute_fixture const &compute,
  std::int64_t count,
  bool submit,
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
  if (submit) {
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

inline auto linear(benchmark::State &state, bool manual, bool submit) -> void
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
  void *mapped = nullptr;
  if (vkMapMemory(ctx.device(), buffer->memory_, 0, buffer->byte_size, 0, &mapped) != VK_SUCCESS) {
    state.SkipWithError("buffer map failed");
    return;
  }
  auto const words = std::span{ static_cast<std::uint32_t *>(mapped), buffer->byte_size / sizeof(std::uint32_t) };
  std::ranges::fill(words, initial_value);
  auto const count = state.range(0);
  auto record = [&](VkCommandBuffer cmd) -> void { record_linear(*buffer, *compute, count, submit, cmd); };
  std::uint64_t executed = 0;
  bool failed = false;
  for (auto iteration : state) {
    (void)iteration;
    auto const result = record_iteration(state, ctx, record, manual, submit);
    if (result == iteration_result::failed) {
      failed = true;
      break;
    }
    if (result == iteration_result::submitted) { ++executed; }
  }

  if (submit && !failed) {
    bool const matches = compute_output_matches(words, count, executed);
    if (!matches) { state.SkipWithError("compute output mismatch"); }
  }
  vkUnmapMemory(ctx.device(), buffer->memory_);
  state.counters.insert_or_assign("passes", static_cast<double>(count));
  state.counters.insert_or_assign("submissions", submit ? 1.0 : 0.0);
}
}// namespace vkexec::bench
#endif
