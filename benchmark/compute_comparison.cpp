#include "compute_buffer.hpp"
#include "recording_allocations.hpp"

#include <vkexec/context.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/sync_wait.hpp>

#include <benchmark/benchmark.h>
#include <stdexec/execution.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr std::uint32_t workgroup_size = 256;
constexpr std::uint32_t buffer_count = 2;
constexpr std::uint32_t input_binding = 0;
constexpr std::uint32_t output_binding = 1;
constexpr std::uint32_t unit_extent = 1;
constexpr std::uint32_t transform_multiplier = 3;
constexpr std::uint32_t transform_increment = 1;
constexpr std::uint32_t initial_value = 1;
constexpr std::uint32_t query_count = 2;
constexpr std::uint32_t start_query = 0;
constexpr std::uint32_t end_query = 1;
constexpr std::int64_t small_elements = 1024;
constexpr std::int64_t medium_elements = 65536;
constexpr std::int64_t large_elements = 1048576;
constexpr std::int64_t single_pass = 1;
constexpr std::int64_t few_passes = 4;
constexpr std::int64_t many_passes = 16;
constexpr std::int64_t dense_passes = 64;
constexpr std::string_view shader = R"(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Input { uint values[]; } source;
layout(set = 0, binding = 1) writeonly buffer Output { uint values[]; } destination;
const uint multiplier = 3;
const uint increment = 1;
void main() {
  uint index = gl_GlobalInvocationID.x;
  destination.values[index] = source.values[index] * multiplier + increment;
}
)";

enum class mode : std::uint8_t { raw_matched, raw_optimized, record_into, owned };
using clock_type = std::chrono::steady_clock;

auto nanoseconds(clock_type::time_point start) -> double
{ return std::chrono::duration<double, std::nano>(clock_type::now() - start).count(); }

// Shared setup is outside measurement. The raw path uses only Vulkan for
// recording, synchronization, command buffer management, and submission.
struct fixture
{
  vkexec::context &ctx_;
  std::array<std::unique_ptr<vkexec::bench::compute_buffer>, buffer_count> buffers_;
  std::array<void *, buffer_count> mapped_{};
  vkexec::handles::compute_pipeline pipeline_;
  std::array<VkDescriptorSet, buffer_count> sets_{};
  VkCommandPool pool_{};
  VkCommandBuffer cmd_{};
  VkFence fence_{};
  VkQueryPool queries_{};
  std::uint32_t timestamp_bits_{};
  float timestamp_period_{};
  std::uint32_t elements_;
  std::uint32_t passes_;
  explicit fixture(vkexec::context &ctx, std::uint32_t elements, std::uint32_t passes)
    : ctx_(ctx), elements_(elements), passes_(passes)
  {}
  fixture(fixture const &) = delete;
  auto operator=(fixture const &) -> fixture & = delete;
  ~fixture()
  {
    if (pool_ != VK_NULL_HANDLE) { vkDestroyCommandPool(ctx_.device(), pool_, nullptr); }
    if (fence_ != VK_NULL_HANDLE) { vkDestroyFence(ctx_.device(), fence_, nullptr); }
    if (queries_ != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx_.device(), queries_, nullptr); }
    vkexec::destroy(ctx_, pipeline_);
    for (std::size_t index{}; index < buffer_count; ++index) {
      if (mapped_[index] != nullptr) { vkUnmapMemory(ctx_.device(), buffers_[index]->memory_); }
    }
  }
  auto bytes() const -> VkDeviceSize { return static_cast<VkDeviceSize>(elements_) * sizeof(std::uint32_t); }
  auto initialize() -> vkexec::status
  {
    for (std::size_t index{}; index < buffer_count; ++index) {
      auto buffer = vkexec::bench::compute_buffer::make(ctx_, bytes());
      if (!buffer) { return vkexec::fail(buffer); }
      buffers_[index] = std::move(*buffer);
      if (vkMapMemory(ctx_.device(), buffers_[index]->memory_, 0, bytes(), 0, &mapped_[index]) != VK_SUCCESS) {
        return vkexec::fail(vkexec::errc::vulkan, "mapping compute comparison buffer failed");
      }
    }
    vkexec::layout_desc layout{};
    layout.bindings_ = { vkexec::buffer_access::readonly, vkexec::buffer_access::writeonly };
    layout.local_size_ = { workgroup_size, unit_extent, unit_extent };
    auto pipeline = vkexec::create(ctx_, shader, layout, "compute_comparison.comp");
    if (!pipeline) { return vkexec::fail(pipeline); }
    pipeline_ = std::move(*pipeline);
    for (std::uint32_t index{}; index < buffer_count; ++index) {
      std::array const bindings{
        vkexec::storage_binding{
          .buffer_ = buffers_[index]->buffer_, .byte_size_ = bytes(), .binding_ = input_binding },
        vkexec::storage_binding{
          .buffer_ = buffers_[(index + 1) % buffer_count]->buffer_, .byte_size_ = bytes(), .binding_ = output_binding }
      };
      auto bound = vkexec::bind_storage(ctx_, pipeline_, bindings);
      if (!bound) { return vkexec::fail(bound); }
      sets_[index] = bound->set_;
    }
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = ctx_.queue_family();
    if (vkCreateCommandPool(ctx_.device(), &pool_info, nullptr, &pool_) != VK_SUCCESS) {
      return vkexec::fail(vkexec::errc::vulkan, "command pool creation failed");
    }
    VkCommandBufferAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocation.commandPool = pool_;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocation.commandBufferCount = unit_extent;
    if (vkAllocateCommandBuffers(ctx_.device(), &allocation, &cmd_) != VK_SUCCESS) {
      return vkexec::fail(vkexec::errc::vulkan, "command buffer allocation failed");
    }
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx_.device(), &fence_info, nullptr, &fence_) != VK_SUCCESS) {
      return vkexec::fail(vkexec::errc::vulkan, "fence creation failed");
    }
    std::uint32_t families{};
    vkGetPhysicalDeviceQueueFamilyProperties(ctx_.physical_device(), &families, nullptr);
    std::vector<VkQueueFamilyProperties> properties(families);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx_.physical_device(), &families, properties.data());
    timestamp_bits_ = properties.at(ctx_.queue_family()).timestampValidBits;
    VkPhysicalDeviceProperties device_properties{};
    vkGetPhysicalDeviceProperties(ctx_.physical_device(), &device_properties);
    timestamp_period_ = device_properties.limits.timestampPeriod;
    if (timestamp_bits_ != 0) {
      VkQueryPoolCreateInfo query_info{};
      query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
      query_info.queryCount = query_count;
      if (vkCreateQueryPool(ctx_.device(), &query_info, nullptr, &queries_) != VK_SUCCESS) {
        return vkexec::fail(vkexec::errc::vulkan, "timestamp query allocation failed");
      }
    }
    return {};
  }
  auto reset_data() -> void
  {
    for (auto *mapping : mapped_) {
      for (auto &value : std::span{ static_cast<std::uint32_t *>(mapping), elements_ }) { value = initial_value; }
    }
  }
  auto validate() const -> bool
  {
    auto expected = initial_value;
    for (std::uint32_t pass{}; pass < passes_; ++pass) {
      expected = expected * transform_multiplier + transform_increment;
    }
    for (auto value : std::span{ static_cast<std::uint32_t const *>(mapped_[passes_ % buffer_count]), elements_ }) {
      if (value != expected) { return false; }
    }
    return true;
  }
  auto dispatch(VkCommandBuffer cmd, std::uint32_t index) const -> void
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline_);
    vkCmdBindDescriptorSets(cmd,
      VK_PIPELINE_BIND_POINT_COMPUTE,
      pipeline_.pipeline_layout_,
      0,
      unit_extent,
      &sets_[index % buffer_count],
      0,
      nullptr);
    vkCmdDispatch(cmd, elements_ / workgroup_size, unit_extent, unit_extent);
  }
  auto boundary(VkCommandBuffer cmd, bool begin) const -> void
  {
    if (begin && queries_ != VK_NULL_HANDLE) {
      vkCmdResetQueryPool(cmd, queries_, start_query, query_count);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, start_query);
    }
    if (!begin) {
      VkMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        unit_extent,
        &barrier,
        0,
        nullptr,
        0,
        nullptr);
      if (queries_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, end_query);
      }
    }
  }
  auto gpu_time() const -> double
  {
    if (queries_ == VK_NULL_HANDLE) { return {}; }
    std::array<std::uint64_t, query_count> ticks{};
    if (vkGetQueryPoolResults(ctx_.device(),
          queries_,
          start_query,
          query_count,
          sizeof(ticks),
          ticks.data(),
          sizeof(ticks.front()),
          VK_QUERY_RESULT_64_BIT)
        != VK_SUCCESS) {
      return -1.0;
    }
    constexpr auto full_width = std::numeric_limits<std::uint64_t>::digits;
    auto const mask = timestamp_bits_ == full_width ? ~std::uint64_t{} : (std::uint64_t{ 1 } << timestamp_bits_) - 1;
    return static_cast<double>((ticks.back() - ticks.front()) & mask) * static_cast<double>(timestamp_period_);
  }
};

struct compute_step
{
  decltype(vkexec::uses(vkexec::buffer_use{}, vkexec::buffer_use{})) resources_;
  fixture const *fixture_;
  std::uint32_t index_;
  auto record(vkexec::context &, VkCommandBuffer cmd, vkexec::detail::pass_cleanup &) const -> vkexec::status
  {
    fixture_->dispatch(cmd, index_);
    return {};
  }
};

struct boundary_step
{
  decltype(vkexec::uses()) resources_;
  fixture const *fixture_;
  bool begin_;
  auto record(vkexec::context &, VkCommandBuffer cmd, vkexec::detail::pass_cleanup &) const -> vkexec::status
  {
    fixture_->boundary(cmd, begin_);
    return {};
  }
};

auto make_graph(fixture const &fixture, bool owned = false) -> vkexec::dynamic_graph_sender
{
  auto graph_builder = vkexec::dynamic_graph_builder{ fixture.ctx_.get_scheduler() };
  if (owned) { graph_builder.append(vkexec::make_pass_adaptor(boundary_step{ {}, &fixture, true })); }
  for (std::uint32_t index{}; index < fixture.passes_; ++index) {
    graph_builder.append(vkexec::make_pass_adaptor(compute_step{
      .resources_ = vkexec::uses(
        vkexec::read(
          fixture.buffers_[index % buffer_count]->buffer_, 0, fixture.bytes(), vkexec::buffer_usage::storage_compute),
        vkexec::write(fixture.buffers_[(index + 1) % buffer_count]->buffer_,
          0,
          fixture.bytes(),
          vkexec::buffer_usage::storage_compute)),
      .fixture_ = &fixture,
      .index_ = index }));
  }
  if (owned) { graph_builder.append(vkexec::make_pass_adaptor(boundary_step{ {}, &fixture, false })); }
  auto graph = std::move(graph_builder).build();
  return graph;
}

// Lower the immutable plan to Vulkan structs during setup. The measured raw
// path emits Vulkan calls directly, matching record_sync's one-call-per-barrier
// policy and the context's synchronization backend. No graph planning is timed.
struct matched_barrier
{
  VkBufferMemoryBarrier2 sync2_{};
  VkBufferMemoryBarrier legacy_{};
  VkPipelineStageFlags src_stage_{};
  VkPipelineStageFlags dst_stage_{};
};
using matched_steps = std::vector<std::vector<matched_barrier>>;

auto prepare_matched(vkexec::detail::prepared_graph const &plan) -> vkexec::result<matched_steps>
{
  matched_steps steps;
  for (auto const &point : plan.synchronization_.steps_) {
    if (!point.buffers_after_.empty() || !point.images_before_.empty() || !point.images_after_.empty()) {
      return vkexec::fail(vkexec::errc::unsupported, "matched baseline requires buffer-only before-pass barriers");
    }
    steps.emplace_back();
    for (auto const &params : point.buffers_before_) {
      matched_barrier barrier;
      auto &sync2 = barrier.sync2_;
      sync2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      sync2.srcStageMask = params.src_stage_;
      sync2.dstStageMask = params.dst_stage_;
      sync2.srcAccessMask = params.src_access_;
      sync2.dstAccessMask = params.dst_access_;
      sync2.srcQueueFamilyIndex = params.src_queue_family_;
      sync2.dstQueueFamilyIndex = params.dst_queue_family_;
      sync2.buffer = params.buffer_;
      sync2.offset = params.offset_;
      sync2.size = params.size_;
      auto src_stage = vkexec::detail::legacy_scope_stage(params.src_stage_, params.src_access_, true);
      auto dst_stage = vkexec::detail::legacy_scope_stage(params.dst_stage_, params.dst_access_, false);
      auto src_access = vkexec::detail::legacy_access_mask(params.src_access_);
      auto dst_access = vkexec::detail::legacy_access_mask(params.dst_access_);
      if (!src_stage || !dst_stage || !src_access || !dst_access) {
        return vkexec::fail(vkexec::errc::unsupported, "matched barrier cannot be represented by legacy Vulkan");
      }
      barrier.src_stage_ = *src_stage;
      barrier.dst_stage_ = *dst_stage;
      auto &legacy = barrier.legacy_;
      legacy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      legacy.srcAccessMask = *src_access;
      legacy.dstAccessMask = *dst_access;
      legacy.srcQueueFamilyIndex = params.src_queue_family_;
      legacy.dstQueueFamilyIndex = params.dst_queue_family_;
      legacy.buffer = params.buffer_;
      legacy.offset = params.offset_;
      legacy.size = params.size_;
      steps.back().push_back(barrier);
    }
  }
  return steps;
}

template<mode mode> auto raw_record(fixture const &fixture, matched_steps const &steps) -> void
{
  for (std::uint32_t index{}; index < fixture.passes_; ++index) {
    if constexpr (mode == mode::raw_matched) {
      for (auto const &barrier : steps.at(index)) {
        if (fixture.ctx_.capabilities().synchronization2_) {
          VkDependencyInfo dependency{};
          dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
          dependency.bufferMemoryBarrierCount = unit_extent;
          dependency.pBufferMemoryBarriers = &barrier.sync2_;
          fixture.ctx_.procs().cmd_pipeline_barrier2_(fixture.cmd_, &dependency);
        } else {
          vkCmdPipelineBarrier(fixture.cmd_,
            barrier.src_stage_,
            barrier.dst_stage_,
            0,
            0,
            nullptr,
            unit_extent,
            &barrier.legacy_,
            0,
            nullptr);
        }
      }
    } else if (index != 0) {
      // One global compute dependency makes the previous write visible to the
      // next read and orders the previous read before the next ping-pong write.
      VkMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(fixture.cmd_,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        unit_extent,
        &barrier,
        0,
        nullptr,
        0,
        nullptr);
    }
    fixture.dispatch(fixture.cmd_, index);
  }
}

auto submit(fixture const &fixture) -> bool
{
  VkSubmitInfo info{};
  info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  info.commandBufferCount = unit_extent;
  info.pCommandBuffers = &fixture.cmd_;
  {
    auto guard = fixture.ctx_.lock_queue(fixture.ctx_.compute_queue());
    if (vkQueueSubmit(fixture.ctx_.compute_queue(), unit_extent, &info, fixture.fence_) != VK_SUCCESS) { return false; }
  }
  // Failure after acceptance cannot safely release resources still in use.
  if (vkWaitForFences(
        fixture.ctx_.device(), unit_extent, &fixture.fence_, VK_TRUE, std::numeric_limits<std::uint64_t>::max())
      != VK_SUCCESS) {
    std::terminate();
  }
  return true;
}

template<mode mode, bool recording_only = false> auto comparison(benchmark::State &state) -> void
{
  auto made = vkexec::try_sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = false }));
  if (!made) {
    state.SkipWithError(made.error().message());
    return;
  }
  auto ctx = std::move(*made);
  fixture fixture{ *ctx, static_cast<std::uint32_t>(state.range(0)), static_cast<std::uint32_t>(state.range(1)) };
  auto initialized = fixture.initialize();
  if (!initialized) {
    state.SkipWithError(initialized.error().message());
    return;
  }
  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(ctx->physical_device(), &properties);
  state.SetLabel(static_cast<char const *>(properties.deviceName));
  auto setup_graph = make_graph(fixture, mode == mode::owned);
  auto plan = vkexec::detail::prepare_graph(
    *ctx, setup_graph.steps_, setup_graph.step_queues_, setup_graph.step_predecessors_, ctx->compute_queue_ref());
  if (!plan) {
    state.SkipWithError(plan.error().message());
    return;
  }
  // Owned marker passes enclose every generated synchronization command only
  // when all steps stay in one queue batch. Refuse a different execution shape.
  if (plan->execution_.batches_.size() != unit_extent) {
    state.SkipWithError("compute comparison requires one execution batch");
    return;
  }
  auto matched = prepare_matched(*plan);
  if (!matched) {
    state.SkipWithError(matched.error().message());
    return;
  }
  std::size_t planned_barriers{};
  for (auto const &point : *matched) { planned_barriers += point.size(); }
  auto const planned_batches = plan->execution_.batches_.size();
  double construction_ns{};
  double recording_ns{};
  double completion_ns{};
  double gpu_ns{};
  std::size_t construction_allocations{};
  std::size_t recording_allocations_count{};
  std::size_t execution_allocations{};
  for (auto const iteration : state) {
    (void)iteration;
    state.PauseTiming();
    fixture.reset_data();
    if constexpr (!recording_only) { state.ResumeTiming(); }
    recording_allocations::begin();
    auto start = clock_type::now();
    vkexec::dynamic_graph_sender graph;
    if constexpr (mode == mode::record_into || mode == mode::owned) {
      graph = make_graph(fixture, mode == mode::owned);
    }
    construction_ns += nanoseconds(start);
    construction_allocations += recording_allocations::end();
    bool success{};
    if constexpr (mode == mode::owned) {
      recording_allocations::begin();
      start = clock_type::now();
      auto done = vkexec::try_sync_wait(std::move(graph));
      completion_ns += nanoseconds(start);
      success = !done.failed() && !done.stopped_ && done.values_.has_value();
      execution_allocations += recording_allocations::end();
    } else {
      if constexpr (recording_only) { state.ResumeTiming(); }
      recording_allocations::begin();
      start = clock_type::now();
      if (vkResetCommandBuffer(fixture.cmd_, 0) != VK_SUCCESS
          || vkResetFences(ctx->device(), unit_extent, &fixture.fence_) != VK_SUCCESS) {
        std::terminate();
      }
      VkCommandBufferBeginInfo begin{};
      begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(fixture.cmd_, &begin) != VK_SUCCESS) { std::terminate(); }
      vkexec::result<vkexec::recorded_graph> recorded = vkexec::fail(vkexec::errc::empty_result);
      fixture.boundary(fixture.cmd_, true);
      if constexpr (mode == mode::raw_matched || mode == mode::raw_optimized) {
        raw_record<mode>(fixture, *matched);
      } else {
        recorded = vkexec::record_into(*ctx, fixture.cmd_, std::move(graph), { ctx->compute_queue_ref() });
        if (!recorded) {
          (void)vkResetCommandBuffer(fixture.cmd_, 0);
          recording_allocations_count += recording_allocations::end();
          state.SkipWithError(recorded.error().message());
          break;
        }
      }
      fixture.boundary(fixture.cmd_, false);
      if (vkEndCommandBuffer(fixture.cmd_) != VK_SUCCESS) { std::terminate(); }
      recording_ns += nanoseconds(start);
      recording_allocations_count += recording_allocations::end();
      if constexpr (recording_only) { state.PauseTiming(); }
      recording_allocations::begin();
      start = clock_type::now();
      success = submit(fixture);
      if (recorded) {
        if (success) {
          if (!recorded->mark_submitted() || !recorded->complete()) { std::terminate(); }
        } else {
          if (vkResetCommandBuffer(fixture.cmd_, 0) != VK_SUCCESS || !recorded->abandon()) { std::terminate(); }
        }
      }
      completion_ns += nanoseconds(start);
      execution_allocations += recording_allocations::end();
    }
    if constexpr (!recording_only) { state.PauseTiming(); }
    auto const duration = fixture.gpu_time();
    bool const valid = success && duration >= 0.0 && fixture.validate();
    gpu_ns += duration;
    state.ResumeTiming();
    if (!valid) {
      state.SkipWithError("execution, timestamp retrieval, or output validation failed");
      break;
    }
  }
  auto const iterations = static_cast<double>(state.iterations());
  if (iterations == 0.0) { return; }
  state.counters["construction_ns"] = construction_ns / iterations;
  if constexpr (mode != mode::owned) { state.counters["recording_ns"] = recording_ns / iterations; }
  state.counters[mode == mode::owned ? "owned_execution_ns" : "submit_completion_ns"] = completion_ns / iterations;
  if (fixture.queries_ != VK_NULL_HANDLE) { state.counters["gpu_ns"] = gpu_ns / iterations; }
  state.counters["construction_cpp_allocations"] = static_cast<double>(construction_allocations) / iterations;
  state.counters["recording_cpp_allocations"] = static_cast<double>(recording_allocations_count) / iterations;
  state.counters["execution_cpp_allocations"] = static_cast<double>(execution_allocations) / iterations;
  state.counters["passes"] = fixture.passes_;
  state.counters["elements"] = fixture.elements_;
  if constexpr (mode != mode::owned) {
    state.counters["command_buffers"] = unit_extent;
    state.counters["queue_submissions"] = unit_extent;
  }
  if constexpr (mode == mode::raw_optimized) {
    state.counters["compute_memory_barriers"] = fixture.passes_ - 1;
  } else if constexpr (mode == mode::raw_matched) {
    state.counters["buffer_barriers"] = static_cast<double>(planned_barriers);
  } else {
    state.counters["planned_buffer_barriers"] = static_cast<double>(planned_barriers);
    state.counters["planned_batches"] = static_cast<double>(planned_batches);
  }
  state.counters["host_memory_barriers"] = unit_extent;
  state.SetItemsProcessed(state.iterations());
}

auto planning(benchmark::State &state) -> void
{
  auto made = vkexec::try_sync_wait_value(vkexec::factory::make_context({ .validation_layers_ = false }));
  if (!made) {
    state.SkipWithError(made.error().message());
    return;
  }
  auto ctx = std::move(*made);
  fixture fixture{ *ctx, static_cast<std::uint32_t>(state.range(0)), static_cast<std::uint32_t>(state.range(1)) };
  auto initialized = fixture.initialize();
  if (!initialized) {
    state.SkipWithError(initialized.error().message());
    return;
  }
  std::size_t allocations{};
  for (auto const iteration : state) {
    (void)iteration;
    state.PauseTiming();
    auto graph = make_graph(fixture);
    state.ResumeTiming();
    recording_allocations::begin();
    auto plan = vkexec::detail::prepare_graph(
      *ctx, graph.steps_, graph.step_queues_, graph.step_predecessors_, ctx->compute_queue_ref());
    allocations += recording_allocations::end();
    benchmark::DoNotOptimize(plan);
    state.PauseTiming();
    bool const valid = plan.has_value();
    plan = vkexec::fail(vkexec::errc::empty_result);
    graph = vkexec::dynamic_graph_sender{};
    state.ResumeTiming();
    if (!valid) {
      state.SkipWithError("compute graph planning failed");
      break;
    }
  }
  if (state.iterations() != 0) {
    state.counters["planning_cpp_allocations"] =
      static_cast<double>(allocations) / static_cast<double>(state.iterations());
  }
}

BENCHMARK(planning)
  ->Name("ComputePlanning/Vkexec")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::raw_matched)
  ->Name("Compute/RawVulkanMatched")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::raw_optimized)
  ->Name("Compute/RawVulkanOptimized")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::record_into)
  ->Name("Compute/VkexecRecordInto")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::owned)
  ->Name("Compute/VkexecOwned")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::raw_matched, true)
  ->Name("ComputeRecording/RawVulkanMatched")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::raw_optimized, true)
  ->Name("ComputeRecording/RawVulkanOptimized")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
BENCHMARK_TEMPLATE(comparison, mode::record_into, true)
  ->Name("ComputeRecording/VkexecRecordInto")
  ->UseRealTime()
  ->ArgsProduct(
    { { small_elements, medium_elements, large_elements }, { single_pass, few_passes, many_passes, dense_passes } });
}// namespace
