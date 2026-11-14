#ifndef VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#define VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#include "../test/support/recording_buffer.hpp"
#include "../test/support/recording_compute.hpp"
#include <benchmark/benchmark.h>
#include <vkexec/barrier.hpp>
#include <vkexec/factory.hpp>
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
  recorded_sequence sequence{};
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
      (void)sequence.complete();
      return;
    }
    if (command_ != VK_NULL_HANDLE) { (void)vkResetCommandBuffer(command_, 0); }
    (void)sequence.abandon();
  }
};

inline auto linear(benchmark::State &state, bool manual, bool submit) -> void
{
  auto made = try_sync_wait_value(factory::make_context({ .validation_layers_ = false }));
  if (!made) {
    state.SkipWithError("Vulkan context unavailable");
    return;
  }
  auto ctx = std::move(*made);
  constexpr auto host_memory = VkMemoryPropertyFlags{ VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT }
                               | VkMemoryPropertyFlags{ VK_MEMORY_PROPERTY_HOST_COHERENT_BIT };
  auto allocated = test::recording_buffer::make(*ctx, host_memory);
  if (!allocated) {
    state.SkipWithError("buffer allocation failed");
    return;
  }
  auto buffer = std::move(*allocated);
  auto pipeline = test::recording_compute::make(*ctx, buffer->buffer_, buffer->byte_size);
  if (!pipeline) {
    state.SkipWithError("compute pipeline failed");
    return;
  }
  auto compute = std::move(*pipeline);
  void *mapped = nullptr;
  if (vkMapMemory(ctx->device(), buffer->memory_, 0, buffer->byte_size, 0, &mapped) != VK_SUCCESS) {
    state.SkipWithError("buffer map failed");
    return;
  }
  auto const words = std::span{ static_cast<std::uint32_t *>(mapped), buffer->byte_size / sizeof(std::uint32_t) };
  std::ranges::fill(words, initial_value);
  auto const count = state.range(0);
  auto record = [&](VkCommandBuffer cmd) -> status {
    for (std::int64_t index = 0; index < count; ++index) {
      if (index != 0) { VKEXEC_TRY(barrier::compute_to_compute(*ctx, cmd)); }
      if (manual) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute->bind_.pipeline_);
        vkCmdBindDescriptorSets(
          cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute->bind_.layout_, 0, 1, &compute->set_, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
      } else {
        record_pass(cmd, compute->bind_, nullptr, 0, dispatch{});
      }
    }
    if (submit) {
      VKEXEC_TRY(buffer_barrier(*ctx,
        cmd,
        buffer_barrier_params{ .buffer_ = buffer->buffer_,
          .size_ = buffer->byte_size,
          .src_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          .dst_stage_ = VK_PIPELINE_STAGE_HOST_BIT,
          .src_access_ = VK_ACCESS_SHADER_WRITE_BIT,
          .dst_access_ = VK_ACCESS_HOST_READ_BIT }));
    }
    return {};
  };
  std::uint64_t executed = 0;
  bool failed = false;
  for (auto iteration : state) {
    (void)iteration;
    // Library submission retires its own sequence. record_into recordings are retired below.
    if (submit && !manual) {
      auto result = try_sync_wait(stdexec::schedule(ctx->get_scheduler()) | custom_pass(record));
      if (!result.has_value()) {
        state.SkipWithError("sequence execution failed");
        failed = true;
        break;
      }
      ++executed;
      continue;
    }

    auto opened = detail::submit_scope::open(*ctx);
    if (!opened) {
      state.SkipWithError("command buffer allocation failed");
      failed = true;
      break;
    }
    auto scope = expected_take(opened);
    external_recording retained;
    if (manual) {
      if (!record(scope.cmd_)) {
        state.SkipWithError("recording failed");
        failed = true;
        break;
      }
    } else {
      auto result =
        record_into(*ctx, scope.cmd_, stdexec::schedule(ctx->get_scheduler()) | custom_pass(record), { scope.queue_ });
      if (!result) {
        state.SkipWithError("record_into failed");
        failed = true;
        break;
      }
      retained.sequence = expected_take(result);
      retained.command_ = scope.cmd_;
      retained.live_ = true;
    }
    if (!scope.end_recording()) {
      retained.retire();
      state.SkipWithError("end recording failed");
      failed = true;
      break;
    }
    if (!submit) {
      // Reset exactly once: external recordings reset inside retire(); manual Vulkan resets here.
      if (retained.live_) {
        retained.retire();
      } else if (vkResetCommandBuffer(scope.cmd_, 0) != VK_SUCCESS) {
        state.SkipWithError("command buffer reset failed");
        failed = true;
        break;
      }
      continue;
    }

    VkFence fence{ VK_NULL_HANDLE };
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device(), &info, nullptr, &fence) != VK_SUCCESS) {
      retained.retire();
      state.SkipWithError("fence failed");
      failed = true;
      break;
    }
    VkSubmitInfo submission{};
    submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submission.commandBufferCount = 1;
    submission.pCommandBuffers = &scope.cmd_;
    auto result = vkQueueSubmit(scope.queue_.queue_, 1, &submission, fence);
    if (result != VK_SUCCESS) {
      (void)vkDeviceWaitIdle(ctx->device());
      vkDestroyFence(ctx->device(), fence, nullptr);
      retained.retire();
      state.SkipWithError("submission failed");
      failed = true;
      break;
    }
    if (retained.live_ && !retained.sequence.mark_submitted()) {
      (void)vkDeviceWaitIdle(ctx->device());
      vkDestroyFence(ctx->device(), fence, nullptr);
      retained.retire();
      state.SkipWithError("mark_submitted failed");
      failed = true;
      break;
    }
    retained.submitted_ = retained.live_;
    result = vkWaitForFences(ctx->device(), 1, &fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) { (void)vkDeviceWaitIdle(ctx->device()); }
    vkDestroyFence(ctx->device(), fence, nullptr);
    if (retained.live_) {
      auto completed = retained.sequence.complete();
      retained.live_ = false;
      if (!completed || result != VK_SUCCESS) {
        state.SkipWithError(result != VK_SUCCESS ? "fence wait failed" : "recording completion failed");
        failed = true;
        break;
      }
    } else if (result != VK_SUCCESS) {
      state.SkipWithError("fence wait failed");
      failed = true;
      break;
    }
    ++executed;
  }
  if (submit && !failed) {
    auto read_word = [](std::span<std::uint32_t> values, std::size_t index) -> std::uint32_t {
      return *static_cast<std::uint32_t const volatile *>(&values[index]);
    };
    auto const expected = static_cast<std::uint32_t>(initial_value + (static_cast<std::uint64_t>(count) * executed));
    bool matches = words.size() > result_index && read_word(words, result_index) == expected;
    for (std::size_t index = 0; index < words.size(); ++index) {
      if (index != result_index && read_word(words, index) != initial_value) { matches = false; }
    }
    if (!matches) { state.SkipWithError("compute output mismatch"); }
  }
  vkUnmapMemory(ctx->device(), buffer->memory_);
  state.counters["passes"] = static_cast<double>(count);
  state.counters["submissions"] = submit ? 1.0 : 0.0;
}
}// namespace vkexec::bench
#endif
