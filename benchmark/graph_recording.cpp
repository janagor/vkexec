#include "../test/support/recording_buffer.hpp"
#include "../test/support/recording_compute.hpp"
#include "recording_allocations.hpp"

#include <stdexec/execution.hpp>
#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/pass_execution.hpp>
#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/recorded_graph.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>
#include <vkexec/sync_wait.hpp>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {
constexpr std::uint32_t query_count = 2;
constexpr std::uint32_t start_query = 0;
constexpr std::uint32_t end_query = 1;
constexpr std::uint32_t dispatch_extent = 1;
constexpr std::uint32_t no_dynamic_offsets = 0;

struct timestamp_queries
{
  VkDevice device_{};
  VkQueryPool pool_{};
  explicit timestamp_queries(VkDevice value) : device_(value) {}
  timestamp_queries(timestamp_queries const &) = delete;
  auto operator=(timestamp_queries const &) -> timestamp_queries & = delete;
  timestamp_queries(timestamp_queries &&) = delete;
  auto operator=(timestamp_queries &&) -> timestamp_queries & = delete;
  ~timestamp_queries()
  {
    if (pool_ != VK_NULL_HANDLE) { vkDestroyQueryPool(device_, pool_, nullptr); }
  }
};
struct compute_step
{
  decltype(vkexec::uses(vkexec::buffer_use{})) resources_;
  vkexec::compute_bind bind_;
  VkQueryPool queries_{};
  bool first_{};
  bool last_{};
  auto record(vkexec::context &ctx, VkCommandBuffer cmd, vkexec::detail::pass_cleanup &cleanup) const -> vkexec::status
  {
    (void)ctx;
    (void)cleanup;
    if (queries_ != VK_NULL_HANDLE && first_) {
      vkCmdResetQueryPool(cmd, queries_, start_query, query_count);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, start_query);
    }
    // record_pass returns void, matching vkCmdDispatch; it has no recording status.
    vkexec::record_pass(cmd,
      bind_,
      nullptr,
      no_dynamic_offsets,
      vkexec::dispatch{ .x_ = dispatch_extent, .y_ = dispatch_extent, .z_ = dispatch_extent });
    if (queries_ != VK_NULL_HANDLE && last_) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, end_query);
    }
    return {};
  }
};

auto make_graph(vkexec::context &ctx,
  VkBuffer buffer,
  vkexec::compute_bind const &bind,
  std::size_t count,
  VkQueryPool queries = VK_NULL_HANDLE,
  bool dag = false) -> vkexec::dynamic_graph_sender
{
  auto graph_builder = vkexec::dynamic_graph_builder{ ctx.get_scheduler() };
  for (std::size_t index{}; index < count; ++index) {
    auto pass = vkexec::make_pass_adaptor(
      compute_step{ .resources_ = vkexec::uses(vkexec::read_write(
                      buffer, 0, vkexec::test::recording_buffer::byte_size, vkexec::buffer_usage::storage_compute)),
        .bind_ = bind,
        .queries_ = queries,
        .first_ = index == 0,
        .last_ = index + 1 == count });
    if (dag) {
      std::vector<std::size_t> incoming;
      if (index != 0) { incoming.push_back(index - 1); }
      (void)graph_builder.append_after(incoming, std::move(pass));
    } else {
      graph_builder.append(std::move(pass));
    }
  }
  auto graph = std::move(graph_builder).build();
  return graph;
}

enum class mode : std::uint8_t {
  manual,
  owned,
  external_prepared,
  external,
  planning,
  owned_execution,
  owned_dag_execution
};

struct recording_metrics
{
  double gpu_ns_{};
  std::size_t allocations_{};
  std::size_t submitted_scopes_{};
};

struct recording_fixture
{
  vkexec::context *ctx_;
  VkBuffer buffer_;
  vkexec::compute_bind const *bind_;
  std::size_t count_;
  vkexec::detail::prepared_graph const *prepared_;
  vkexec::buffer_barrier_params const *barrier_;
  timestamp_queries const *queries_;
  std::uint32_t timestamp_bits_;
  float timestamp_period_;
  std::size_t scopes_per_execution_;
};

auto timestamp_duration(recording_fixture const &fixture) -> double
{
  if (fixture.queries_->pool_ == VK_NULL_HANDLE) { return {}; }
  std::array<std::uint64_t, query_count> ticks{};
  if (vkGetQueryPoolResults(fixture.ctx_->device(),
        fixture.queries_->pool_,
        start_query,
        query_count,
        sizeof(ticks),
        ticks.data(),
        sizeof(ticks.front()),
        VK_QUERY_RESULT_64_BIT)
      != VK_SUCCESS) {
    return {};
  }
  constexpr auto timestamp_width = std::numeric_limits<std::uint64_t>::digits;
  auto const mask =
    fixture.timestamp_bits_ == timestamp_width ? ~std::uint64_t{} : (std::uint64_t{ 1 } << fixture.timestamp_bits_) - 1;
  return static_cast<double>((ticks.back() - ticks.front()) & mask) * static_cast<double>(fixture.timestamp_period_);
}

template<mode mode>
auto record_commands(recording_fixture const &fixture,
  vkexec::detail::submit_scope &scope,
  vkexec::dynamic_graph_sender &input,
  vkexec::result<vkexec::recorded_graph> &recorded) -> vkexec::status
{
  if constexpr (mode == mode::manual) {
    for (std::size_t index{}; index < fixture.count_; ++index) {
      if (index != 0) {
        auto const status = vkexec::buffer_barrier(*fixture.ctx_, scope.cmd_, *fixture.barrier_);
        if (!status) { return status; }
      }
      vkexec::record_pass(scope.cmd_,
        *fixture.bind_,
        nullptr,
        no_dynamic_offsets,
        vkexec::dispatch{ .x_ = dispatch_extent, .y_ = dispatch_extent, .z_ = dispatch_extent });
    }
    return {};
  } else if constexpr (mode == mode::owned) {
    auto const info = vkexec::detail::recording_info(scope.queue_);
    for (auto const &batch : fixture.prepared_->execution_.batches_) {
      auto const status = vkexec::detail::record_sync_batch(
        *fixture.ctx_, scope.cmd_, scope.cleanup_, info, batch, fixture.prepared_->synchronization_, input.steps_);
      if (!status) { return status; }
    }
    return {};
  } else if constexpr (mode == mode::external_prepared) {
    return vkexec::detail::record_external(
      *fixture.ctx_, scope.cmd_, scope.queue_, *fixture.prepared_, input.steps_, scope.cleanup_);
  } else {
    recorded = vkexec::record_into(*fixture.ctx_, scope.cmd_, std::move(input), { scope.queue_ });
    return {};
  }
}

auto discard_recording(vkexec::detail::submit_scope &scope, vkexec::result<vkexec::recorded_graph> &recorded) -> void
{
  // Reset commands before releasing resources retained by an unsubmitted recording.
  if (vkResetCommandBuffer(scope.cmd_, 0) != VK_SUCCESS) { std::terminate(); }
  if (recorded) {
    auto const abandoned = recorded->abandon();
    if (!abandoned) { std::terminate(); }
  }
}

auto submit_recording(benchmark::State &state,
  recording_fixture const &fixture,
  vkexec::detail::submit_scope &scope,
  vkexec::result<vkexec::recorded_graph> &recorded,
  recording_metrics &metrics) -> void
{
  auto const submitted = fixture.ctx_->submit_and_wait(scope.cmd_, scope.queue_);
  if (submitted) { metrics.gpu_ns_ += timestamp_duration(fixture); }
  if (recorded) {
    // Submission may fail after the queue accepted the buffer. Its resources
    // cannot be abandoned while that work may still be in flight.
    if (!submitted) { std::terminate(); }
    auto const marked = recorded->mark_submitted();
    auto const completed = marked ? recorded->complete() : marked;
    if (!completed) { state.SkipWithError(completed.error().message()); }
  }
  if (!submitted) { state.SkipWithError("submission failed"); }
  scope.release();
}

template<mode mode>
auto record_iteration(benchmark::State &state,
  recording_fixture const &fixture,
  vkexec::dynamic_graph_sender &input,
  recording_metrics &metrics) -> bool
{
  auto opened = vkexec::detail::submit_scope::open(*fixture.ctx_);
  if (!opened) {
    state.SkipWithError(opened.error().message());
    state.ResumeTiming();
    return false;
  }
  auto scope = vkexec::expected_take(opened);
  vkexec::result<vkexec::recorded_graph> recorded = vkexec::fail(vkexec::errc::empty_result);
  if (fixture.queries_->pool_ != VK_NULL_HANDLE) {
    vkCmdResetQueryPool(scope.cmd_, fixture.queries_->pool_, start_query, query_count);
    vkCmdWriteTimestamp(scope.cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fixture.queries_->pool_, start_query);
  }
  state.ResumeTiming();
  recording_allocations::begin();
  auto const status = record_commands<mode>(fixture, scope, input, recorded);
  metrics.allocations_ += recording_allocations::end();
  state.PauseTiming();
  if (fixture.queries_->pool_ != VK_NULL_HANDLE) {
    vkCmdWriteTimestamp(scope.cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fixture.queries_->pool_, end_query);
  }
  if (!status || (mode == mode::external && !recorded)) {
    discard_recording(scope, recorded);
    state.SkipWithError("recording failed");
    state.ResumeTiming();
    return false;
  }
  auto const ended = scope.end_recording();
  if (!ended) {
    discard_recording(scope, recorded);
    state.SkipWithError(ended.error().message());
    state.ResumeTiming();
    return false;
  }
  submit_recording(state, fixture, scope, recorded, metrics);
  state.ResumeTiming();
  return true;
}

auto execute_iteration(benchmark::State &state,
  recording_fixture const &fixture,
  vkexec::dynamic_graph_sender &input,
  recording_metrics &metrics) -> bool
{
  state.ResumeTiming();
  recording_allocations::begin();
  auto done = vkexec::try_sync_wait(std::move(input));
  metrics.allocations_ += recording_allocations::end();
  if (done.failed()) {
    state.SkipWithError("owned execution failed");
    return false;
  }
  state.PauseTiming();
  metrics.submitted_scopes_ += fixture.scopes_per_execution_;
  metrics.gpu_ns_ += timestamp_duration(fixture);
  state.ResumeTiming();
  return true;
}

template<mode mode> auto run_iterations(benchmark::State &state, recording_fixture const &fixture) -> recording_metrics
{
  recording_metrics metrics;
  constexpr bool executes_owned = mode == mode::owned_execution || mode == mode::owned_dag_execution;
  for (auto const iteration : state) {
    (void)iteration;
    state.PauseTiming();
    auto input = make_graph(*fixture.ctx_,
      fixture.buffer_,
      *fixture.bind_,
      fixture.count_,
      executes_owned ? fixture.queries_->pool_ : VK_NULL_HANDLE,
      mode == mode::owned_dag_execution);
    if constexpr (mode == mode::planning) {
      state.ResumeTiming();
      recording_allocations::begin();
      auto plan = vkexec::detail::prepare_graph(
        *fixture.ctx_, input.steps_, input.step_queues_, input.step_predecessors_, fixture.ctx_->compute_queue_ref());
      metrics.allocations_ += recording_allocations::end();
      benchmark::DoNotOptimize(plan);
    } else if constexpr (executes_owned) {
      if (!execute_iteration(state, fixture, input, metrics)) { break; }
    } else {
      if (!record_iteration<mode>(state, fixture, input, metrics)) { break; }
    }
    state.PauseTiming();
    input = vkexec::dynamic_graph_sender{};
    state.ResumeTiming();
  }
  return metrics;
}

template<mode mode> auto recording(benchmark::State &state) -> void
{
  auto made = vkexec::try_sync_wait_value(vkexec::factory::make_context());
  if (!made) {
    state.SkipWithError(made.error().message());
    return;
  }
  auto ctx = std::move(*made);
  auto allocated = vkexec::test::recording_buffer::make(*ctx);
  if (!allocated) {
    state.SkipWithError(allocated.error().message());
    return;
  }
  auto buffer = std::move(*allocated);
  auto const count = static_cast<std::size_t>(state.range(0));
  auto compute_result = vkexec::test::recording_compute::make(*ctx, buffer->buffer_, buffer->byte_size);
  if (!compute_result) {
    state.SkipWithError(compute_result.error().message());
    return;
  }
  auto compute = std::move(*compute_result);
  constexpr bool dag = mode == mode::owned_dag_execution;
  auto graph = make_graph(*ctx, buffer->buffer_, compute->bind_, count, VK_NULL_HANDLE, dag);
  auto prepared = vkexec::detail::prepare_graph(
    *ctx, graph.steps_, graph.step_queues_, graph.step_predecessors_, ctx->compute_queue_ref());
  if (!prepared) {
    state.SkipWithError(prepared.error().message());
    return;
  }
  std::size_t barrier_count{};
  for (auto const &point : prepared->synchronization_.steps_) {
    barrier_count += point.images_before_.size() + point.images_after_.size() + point.buffers_before_.size()
                     + point.buffers_after_.size();
  }
  vkexec::buffer_barrier_params const barrier{ .buffer_ = buffer->buffer_,
    .size_ = buffer->byte_size,
    .src_stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    .dst_stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    .src_access_ = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    .dst_access_ = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT };
  timestamp_queries queries{ ctx->device() };
  VkQueryPoolCreateInfo query_info{};
  query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  query_info.queryCount = query_count;
  std::uint32_t family_count{};
  vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical_device(), &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical_device(), &family_count, families.data());
  auto const timestamp_bits = families.at(ctx->compute_queue_ref().family_).timestampValidBits;
  if (timestamp_bits != 0) { (void)vkCreateQueryPool(ctx->device(), &query_info, nullptr, &queries.pool_); }
  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(ctx->physical_device(), &properties);
  state.SetLabel(static_cast<char const *>(properties.deviceName));
  // Count owned submit scopes, including the empty-graph scope and any DAG join.
  auto scopes_per_execution = std::max(std::size_t{ 1 }, prepared->execution_.batches_.size());
  if (!graph.step_predecessors_.empty() && vkexec::detail::terminal_batches(prepared->execution_).size() > 1) {
    ++scopes_per_execution;
  }
  auto const metrics = run_iterations<mode>(state,
    recording_fixture{ .ctx_ = ctx.get(),
      .buffer_ = buffer->buffer_,
      .bind_ = &compute->bind_,
      .count_ = count,
      .prepared_ = &*prepared,
      .barrier_ = &barrier,
      .queries_ = &queries,
      .timestamp_bits_ = timestamp_bits,
      .timestamp_period_ = properties.limits.timestampPeriod,
      .scopes_per_execution_ = scopes_per_execution });
  state.counters.insert_or_assign(
    "temporary_allocations", static_cast<double>(metrics.allocations_) / static_cast<double>(state.iterations()));
  if constexpr (mode != mode::planning) {
    if (queries.pool_ != VK_NULL_HANDLE) {
      state.counters.insert_or_assign("gpu_ns", metrics.gpu_ns_ / static_cast<double>(state.iterations()));
    }
  }
  state.counters.insert_or_assign("passes", static_cast<double>(count));
  state.counters.insert_or_assign("barriers", static_cast<double>(barrier_count));
  state.counters.insert_or_assign(
    "recording_submissions", static_cast<double>(metrics.submitted_scopes_) / static_cast<double>(state.iterations()));
  state.counters.insert_or_assign("descriptor_allocations", 0.0);
}
constexpr std::int64_t small_pass_count = 8;
constexpr std::int64_t medium_pass_count = 32;
constexpr std::int64_t large_pass_count = 128;
constexpr std::int64_t dense_pass_count = 512;
BENCHMARK_TEMPLATE(recording, mode::manual)
  ->Name("ManualRecording")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::owned)
  ->Name("OwnedRecorder")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::external_prepared)
  ->Name("ExternalRecorder")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::external)
  ->Name("RecordInto")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::planning)
  ->Name("GraphPlanning")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::owned_execution)
  ->Name("OwnedExecution")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
BENCHMARK_TEMPLATE(recording, mode::owned_dag_execution)
  ->Name("OwnedExecutionDag")
  ->Arg(small_pass_count)
  ->Arg(medium_pass_count)
  ->Arg(large_pass_count)
  ->Arg(dense_pass_count);
}// namespace
