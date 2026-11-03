#include <vkexec/detail/pass_execution.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/detail/resource_state_tracker.hpp>
#include <vkexec/detail/resource_state_tracker_helpers.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan_core.h>

namespace {

constexpr std::size_t first_step = 0;
constexpr std::size_t one_step = 1;
constexpr std::size_t two_steps = 2;
constexpr std::size_t four_steps = 4;
constexpr std::size_t run_length = 8;
constexpr std::size_t dense_width = 8;
constexpr std::size_t fan_in_width = 4;
constexpr std::size_t fan_in_group = fan_in_width + one_step;
constexpr VkDeviceSize buffer_stride = 64;
constexpr std::uint32_t first_family = 0;
constexpr std::uint32_t second_family = 1;
constexpr std::size_t eight_nodes = 8;
constexpr std::size_t thirty_two_nodes = 32;
constexpr std::size_t one_hundred_twenty_eight_nodes = 128;
constexpr std::size_t five_hundred_twelve_nodes = 512;

enum class planning_stage : std::uint8_t {
  dag,
  resource_sync,
  resource_dependencies,
  complete,
};

enum class shape : std::uint8_t {
  linear,
  independent,
  fork_join,
  alternating_queues,
  same_queue_runs,
  resource_hazard_chain,
  dense_dag,
  mixed_queue_hazards,
  resource_fan_in,
};

enum class queue_layout : std::uint8_t {
  same_family,
  different_families,
};

struct resource_step
{
  std::array<vkexec::buffer_use, fan_in_width> resources_{};
  std::size_t resource_count_{};

  [[nodiscard]] auto declare_resources(vkexec::detail::resource_state_tracker &tracker,
    std::size_t index,
    vkexec::queue_ref queue,
    bool /*crosses_families*/) -> vkexec::status
  {
    for (std::size_t resource{}; resource < resource_count_; ++resource) {
      VKEXEC_TRY(tracker.use(resources_.at(resource), index, queue.family_, queue.queue_));
    }
    return {};
  }
};

struct graph_input
{
  std::vector<vkexec::queue_affinity> queues_;
  std::vector<std::vector<std::size_t>> predecessors_;
  std::vector<resource_step> steps_;
  vkexec::queue_ref default_queue_;
};

[[nodiscard]] auto uses_second_queue(shape topology, std::size_t index) -> bool
{
  if (topology == shape::alternating_queues || topology == shape::mixed_queue_hazards) {
    return index % two_steps == one_step;
  }
  if (topology == shape::same_queue_runs) { return index / run_length % two_steps == one_step; }
  if (topology == shape::fork_join) { return index % four_steps == two_steps; }
  return topology == shape::resource_fan_in && index % fan_in_group == fan_in_width;
}

auto add_predecessors(std::vector<std::size_t> &incoming, shape topology, std::size_t index) -> void
{
  if (index == first_step) { return; }
  switch (topology) {
  case shape::independent:
  case shape::resource_hazard_chain:
  case shape::mixed_queue_hazards:
  case shape::resource_fan_in:
    break;
  case shape::fork_join:
    if (index % four_steps == one_step || index % four_steps == two_steps) {
      incoming.push_back(index - (index % four_steps == two_steps ? two_steps : one_step));
    } else if (index % four_steps == four_steps - one_step) {
      incoming.push_back(index - one_step);
      incoming.push_back(index - two_steps);
    } else {
      incoming.push_back(index - one_step);
    }
    break;
  case shape::dense_dag:
    for (std::size_t distance = one_step; distance <= dense_width && distance <= index; ++distance) {
      incoming.push_back(index - distance);
    }
    break;
  default:
    incoming.push_back(index - one_step);
    break;
  }
}

[[nodiscard]] auto make_resource_step(VkBuffer buffer, shape topology, std::size_t index) -> resource_step
{
  resource_step step{};
  if (topology == shape::resource_fan_in && index % fan_in_group == fan_in_width) {
    for (std::size_t distance = fan_in_width; distance != 0; --distance) {
      step.resources_.at(step.resource_count_++) = vkexec::read(buffer,
        static_cast<VkDeviceSize>(index - distance) * buffer_stride,
        buffer_stride,
        vkexec::buffer_usage::uniform_compute);
    }
  } else {
    bool const shared = topology == shape::resource_hazard_chain || topology == shape::mixed_queue_hazards;
    step.resources_.front() = vkexec::write(buffer,
      shared ? VkDeviceSize{} : static_cast<VkDeviceSize>(index) * buffer_stride,
      buffer_stride,
      vkexec::buffer_usage::storage_compute);
    step.resource_count_ = one_step;
  }
  return step;
}

[[nodiscard]] auto make_input(std::size_t count, shape topology, queue_layout layout) -> graph_input
{
  static char first_queue_storage{};
  static char second_queue_storage{};
  static char buffer_storage{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque benchmark-only queue handle
  vkexec::queue_ref const first{ .queue_ = reinterpret_cast<VkQueue>(&first_queue_storage), .family_ = first_family };
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque benchmark-only queue handle
  vkexec::queue_ref const second{ .queue_ = reinterpret_cast<VkQueue>(&second_queue_storage),
    .family_ = layout == queue_layout::same_family ? first_family : second_family };
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque benchmark-only buffer handle
  auto *const buffer = reinterpret_cast<VkBuffer>(&buffer_storage);
  graph_input input{ .queues_ = {}, .predecessors_ = {}, .steps_ = {}, .default_queue_ = first };
  input.queues_.reserve(count);
  input.predecessors_.resize(count);
  input.steps_.reserve(count);
  for (std::size_t index{}; index < count; ++index) {
    input.queues_.emplace_back(uses_second_queue(topology, index) ? second : first);
    add_predecessors(input.predecessors_.at(index), topology, index);
    input.steps_.push_back(make_resource_step(buffer, topology, index));
  }
  return input;
}

[[nodiscard]] auto edge_count(vkexec::detail::execution_plan const &plan) -> std::size_t
{
  std::size_t total{};
  for (auto const &batch : plan.batches_) { total += batch.predecessors_.size(); }
  return total;
}

auto set_counters(benchmark::State &state,
  graph_input const &input,
  vkexec::detail::execution_plan const &plan,
  vkexec::detail::resource_sync_plan const &sync) -> void
{
  std::size_t explicit_dependencies{};
  std::size_t resource_uses{};
  for (auto const &incoming : input.predecessors_) { explicit_dependencies += incoming.size(); }
  for (auto const &step : input.steps_) { resource_uses += step.resource_count_; }
  state.counters.insert_or_assign("steps", static_cast<double>(input.steps_.size()));
  state.counters.insert_or_assign("resource_use_count", static_cast<double>(resource_uses));
  state.counters.insert_or_assign("resource_dependencies", static_cast<double>(sync.dependencies_.size()));
  state.counters.insert_or_assign("explicit_dependencies", static_cast<double>(explicit_dependencies));
  state.counters.insert_or_assign("batch_count", static_cast<double>(plan.batches_.size()));
  state.counters.insert_or_assign("dependency_edge_count", static_cast<double>(edge_count(plan)));
  std::size_t queue_count{};
  if (!input.queues_.empty()) {
    queue_count = one_step;
    for (auto const &queue : input.queues_) {
      if (!vkexec::detail::same_queue(
            queue.value_or(input.default_queue_), input.queues_.front().value_or(input.default_queue_))) {
        queue_count = two_steps;
        break;
      }
    }
  }
  state.counters.insert_or_assign("queue_count", static_cast<double>(queue_count));
}

[[nodiscard]] auto plan_graph(graph_input const &input) -> vkexec::result<vkexec::detail::execution_plan>
{ return vkexec::detail::plan_dag(input.queues_, input.predecessors_, input.default_queue_); }

[[nodiscard]] auto expected_resource_dependencies(std::size_t count, shape topology) -> std::size_t
{
  if (topology == shape::resource_hazard_chain || topology == shape::mixed_queue_hazards) {
    return count == 0 ? 0 : count - one_step;
  }
  if (topology == shape::resource_fan_in) { return count / fan_in_group * fan_in_width; }
  return 0;
}

auto run_benchmark(benchmark::State &state, planning_stage stage) -> void
{
  auto const count = static_cast<std::size_t>(state.range(0));
  auto const topology = static_cast<shape>(state.range(1));
  auto const layout = static_cast<queue_layout>(state.range(2));
  auto input = make_input(count, topology, layout);
  auto initial = plan_graph(input);
  if (!initial) {
    state.SkipWithError(initial.error().message());
    return;
  }
  auto sync = vkexec::detail::plan_resource_sync(*initial, input.steps_);
  if (!sync) {
    state.SkipWithError(sync.error().message());
    return;
  }
  if (sync->dependencies_.size() != expected_resource_dependencies(count, topology)) {
    state.SkipWithError("unexpected resource dependency count");
    return;
  }
  vkexec::detail::execution_plan last_plan = *initial;

  // NOLINTNEXTLINE(readability-identifier-length) -- Google Benchmark keep-running idiom
  for ([[maybe_unused]] auto _ : state) {
    if (stage == planning_stage::dag) {
      auto planned = plan_graph(input);
      benchmark::DoNotOptimize(planned);
    } else if (stage == planning_stage::resource_sync) {
      auto planned_sync = vkexec::detail::plan_resource_sync(*initial, input.steps_);
      benchmark::DoNotOptimize(planned_sync);
    } else if (stage == planning_stage::resource_dependencies) {
      state.PauseTiming();
      last_plan = *initial;
      state.ResumeTiming();
      vkexec::detail::add_resource_dependencies(last_plan, *sync);
      benchmark::DoNotOptimize(last_plan);
    } else {
      auto planned = plan_graph(input);
      if (!planned) {
        state.SkipWithError(planned.error().message());
        return;
      }
      auto planned_sync = vkexec::detail::plan_resource_sync(*planned, input.steps_);
      if (!planned_sync) {
        state.SkipWithError(planned_sync.error().message());
        return;
      }
      vkexec::detail::add_resource_dependencies(*planned, *planned_sync);
      benchmark::DoNotOptimize(planned);
      benchmark::DoNotOptimize(planned_sync);
    }
  }
  if (stage == planning_stage::complete) { vkexec::detail::add_resource_dependencies(last_plan, *sync); }
  set_counters(state, input, last_plan, *sync);
}

auto bm_plan_dag(benchmark::State &state) -> void { run_benchmark(state, planning_stage::dag); }
auto bm_resource_sync(benchmark::State &state) -> void { run_benchmark(state, planning_stage::resource_sync); }
auto bm_add_resource_dependencies(benchmark::State &state) -> void
{ run_benchmark(state, planning_stage::resource_dependencies); }
auto bm_complete_planning(benchmark::State &state) -> void { run_benchmark(state, planning_stage::complete); }

auto register_cases(benchmark::Benchmark *entry) -> void
{
  constexpr std::array sizes{
    eight_nodes, thirty_two_nodes, one_hundred_twenty_eight_nodes, five_hundred_twelve_nodes
  };
  constexpr std::array shapes{ shape::linear,
    shape::independent,
    shape::fork_join,
    shape::alternating_queues,
    shape::same_queue_runs,
    shape::resource_hazard_chain,
    shape::dense_dag,
    shape::mixed_queue_hazards,
    shape::resource_fan_in };
  constexpr std::array layouts{ queue_layout::same_family, queue_layout::different_families };
  for (auto const size : sizes) {
    for (auto const topology : shapes) {
      for (auto const layout : layouts) {
        bool const uses_second_queue = topology == shape::fork_join || topology == shape::alternating_queues
                                       || topology == shape::mixed_queue_hazards || topology == shape::resource_fan_in
                                       || (topology == shape::same_queue_runs && size > run_length);
        if (layout == queue_layout::different_families && !uses_second_queue) { continue; }
        entry->Args(
          { static_cast<std::int64_t>(size), static_cast<std::int64_t>(topology), static_cast<std::int64_t>(layout) });
      }
    }
  }
  entry->Unit(benchmark::kMicrosecond);
}

BENCHMARK(bm_plan_dag)->Apply(register_cases);
BENCHMARK(bm_resource_sync)->Apply(register_cases);
BENCHMARK(bm_add_resource_dependencies)->Apply(register_cases);
BENCHMARK(bm_complete_planning)->Apply(register_cases);

}// namespace
