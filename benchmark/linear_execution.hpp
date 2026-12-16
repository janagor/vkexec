#ifndef VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#define VKEXEC_BENCHMARK_LINEAR_EXECUTION_HPP
#include "../test/support/command_buffer.hpp"
#include "../test/support/recording_buffer.hpp"
#include "../test/support/recording_compute.hpp"
#include "native_device.hpp"
#include <benchmark/benchmark.h>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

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

// Two timestamps from the same queue, read after submission retirement.
struct gpu_timestamps
{
  VkDevice device_;
  VkQueryPool pool_{ VK_NULL_HANDLE };
  std::uint32_t valid_bits_{};
  double period_{};

  gpu_timestamps(VkDevice device, VkPhysicalDevice physical, std::uint32_t family, bool enabled) : device_(device)
  {
    if (!enabled) { return; }
    std::uint32_t count{};
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    valid_bits_ = families.at(family).timestampValidBits;
    if (valid_bits_ == 0) { return; }
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical, &properties);
    period_ = static_cast<double>(properties.limits.timestampPeriod);
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 2;
    if (vkCreateQueryPool(device_, &info, nullptr, &pool_) != VK_SUCCESS) { pool_ = VK_NULL_HANDLE; }
  }

  gpu_timestamps(gpu_timestamps const &) = delete;
  auto operator=(gpu_timestamps const &) -> gpu_timestamps & = delete;
  gpu_timestamps(gpu_timestamps &&) = delete;
  auto operator=(gpu_timestamps &&) -> gpu_timestamps & = delete;
  ~gpu_timestamps()
  {
    if (pool_ != VK_NULL_HANDLE) { vkDestroyQueryPool(device_, pool_, nullptr); }
  }

  auto begin(VkCommandBuffer cmd) const -> void
  {
    if (pool_ == VK_NULL_HANDLE) { return; }
    vkCmdResetQueryPool(cmd, pool_, 0, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, pool_, 0);
  }

  auto end(VkCommandBuffer cmd) const -> void
  {
    if (pool_ != VK_NULL_HANDLE) { vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, pool_, 1); }
  }

  [[nodiscard]] auto read() const -> std::optional<double>
  {
    std::array<std::uint64_t, 2> ticks{};
    if (vkGetQueryPoolResults(
          device_, pool_, 0, 2, sizeof(ticks), ticks.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
        != VK_SUCCESS) {
      return std::nullopt;
    }
    auto const mask = UINT64_MAX >> (64U - valid_bits_);
    return static_cast<double>((ticks.back() - ticks.front()) & mask) * period_;
  }
};

template<std::size_t... indices, class Record>
auto record_iteration(benchmark::State &state,
  queue_context &ctx,
  Record const &record,
  test::command_buffer &commands,
  bool manual,
  std::index_sequence<indices...> /*indices_tag*/) -> bool
{
  if (!manual) {
    auto work = (stdexec::schedule(ctx.get_scheduler()) | ...
                  | vkexec::record([&, index = indices](VkCommandBuffer cmd) -> void { record(cmd, index); }))
                | stdexec::then([]() noexcept -> bool { return true; })
                | stdexec::upon_error([](auto const & /*error*/) noexcept -> bool { return false; });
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
  (record(commands.cmd_, indices), ...);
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

inline auto record_dispatch(test::compute_fixture const &compute, VkCommandBuffer cmd) -> void
{
  // The first dispatch also depends on the previous iteration's writes.
  VkMemoryBarrier dependency{};
  dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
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
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute.pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute.layout_, 0, 1, &compute.set_, 0, nullptr);
  vkCmdDispatch(cmd, 1, 1, 1);
}

inline auto make_host_visible(test::recording_buffer const &buffer, VkCommandBuffer cmd) -> void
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

template<std::size_t dispatches> auto linear(benchmark::State &state, bool manual) -> void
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
  gpu_timestamps const timestamps{ ctx.device(), made->physical_device(), ctx.queue_family(), state.range(0) != 0 };
  auto record = [&](VkCommandBuffer cmd, std::size_t index) -> void {
    if (index == 0) { timestamps.begin(cmd); }
    record_dispatch(*compute, cmd);
    if (index + 1 == dispatches) {
      make_host_visible(*buffer, cmd);
      timestamps.end(cmd);
    }
  };
  std::uint64_t executed = 0;
  double gpu_ns = 0.0;
  bool failed = false;
  for (auto iteration : state) {
    (void)iteration;
    if (!record_iteration(state, ctx, record, commands, manual, std::make_index_sequence<dispatches>{})) {
      failed = true;
      break;
    }
    if (timestamps.pool_ != VK_NULL_HANDLE) {
      state.PauseTiming();
      auto const sample = timestamps.read();
      state.ResumeTiming();
      if (!sample) {
        state.SkipWithError("failed to read retired GPU timestamps");
        failed = true;
        break;
      }
      gpu_ns += *sample;
    }
    ++executed;
  }

  if (!failed) {
    bool const matches = compute_output_matches(words, dispatches, executed);
    if (!matches) { state.SkipWithError("compute output mismatch"); }
  }
  vkUnmapMemory(ctx.device(), buffer->memory_);
  if (timestamps.pool_ != VK_NULL_HANDLE && executed != 0) {
    state.counters.insert_or_assign("gpu_ns", gpu_ns / static_cast<double>(executed));
  }
  state.counters.insert_or_assign("dispatches", static_cast<double>(dispatches));
  state.counters.insert_or_assign("submissions", 1.0);
}
}// namespace vkexec::bench
#endif
