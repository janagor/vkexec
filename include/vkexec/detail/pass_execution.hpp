#ifndef VKEXEC_DETAIL_PASS_EXECUTION_HPP
#define VKEXEC_DETAIL_PASS_EXECUTION_HPP

#include <vkexec/detail/pass_steps.hpp>

namespace vkexec::detail {

struct execution_batch
{
  queue_ref queue_{};
  std::size_t first_step_{};
  std::size_t end_step_{};
  std::vector<std::size_t> predecessors_;
};

struct execution_plan
{
  std::vector<execution_batch> batches_;
};

[[nodiscard]] inline auto same_queue(queue_ref lhs, queue_ref rhs) noexcept -> bool
{ return lhs.queue_ == rhs.queue_ && lhs.family_ == rhs.family_; }

[[nodiscard]] inline auto plan_batches(std::span<queue_affinity const> queues, queue_ref default_queue)
  -> execution_plan
{
  execution_plan plan;
  std::size_t index{};
  for (queue_affinity const &affinity : queues) {
    queue_ref const queue = affinity.value_or(default_queue);
    if (plan.batches_.empty() || !same_queue(plan.batches_.back().queue_, queue)) {
      plan.batches_.push_back(execution_batch{
        .queue_ = queue, .first_step_ = index, .end_step_ = index + std::size_t{ 1 }, .predecessors_ = {} });
      if (plan.batches_.size() > std::size_t{ 1 }) {
        plan.batches_.back().predecessors_.push_back(plan.batches_.size() - std::size_t{ 2 });
      }
    } else {
      plan.batches_.back().end_step_ = index + 1;
    }
    ++index;
  }
  return plan;
}

//! DAG nodes are appended in topological order. Each node gets its own batch
//! so independent nodes can run on separate queues without an implicit wait.
[[nodiscard]] inline auto plan_dag(std::span<queue_affinity const> queues,
  std::span<std::vector<std::size_t> const> predecessors,
  queue_ref default_queue) -> result<execution_plan>
{
  if (queues.size() != predecessors.size()) { return fail(errc::invalid_argument, "DAG queue count mismatch"); }
  execution_plan plan;
  plan.batches_.reserve(queues.size());
  for (std::size_t index{}; index < queues.size(); ++index) {
    auto const &incoming = predecessors.subspan(index).front();
    for (std::size_t const predecessor : incoming) {
      if (predecessor >= index) { return fail(errc::invalid_argument, "DAG predecessor must precede its node"); }
      if (std::ranges::count(incoming, predecessor) != std::size_t{ 1 }) {
        return fail(errc::invalid_argument, "duplicate DAG predecessor");
      }
    }
    plan.batches_.push_back(execution_batch{ .queue_ = queues.subspan(index).front().value_or(default_queue),
      .first_step_ = index,
      .end_step_ = index + std::size_t{ 1 },
      .predecessors_ = incoming });
  }
  return plan;
}

[[nodiscard]] inline auto plan_execution(std::size_t step_count,
  std::span<queue_affinity const> queues,
  queue_ref default_queue) -> result<execution_plan>
{
  if (!queues.empty() && queues.size() != step_count) {
    return fail(errc::invalid_argument, "pass queue count mismatch");
  }
  std::vector<queue_affinity> default_queues;
  if (queues.empty()) { default_queues.resize(step_count); }
  return plan_batches(queues.empty() ? std::span<queue_affinity const>{ default_queues } : queues, default_queue);
}

template<class StepStorage>
[[nodiscard]] constexpr auto pass_step_count(StepStorage const &steps) noexcept -> std::size_t
{
  if constexpr (requires { steps.size(); }) {
    return steps.size();
  } else {
    return std::tuple_size_v<StepStorage>;
  }
}

template<class StepStorage>
[[nodiscard]] auto
  record_batch_steps(context &facade, submit_scope &scope, execution_batch const &batch, StepStorage &steps) -> status
{
  auto const info = recording_info(scope.queue_);
  if constexpr (requires { steps.size(); }) {
    for (std::size_t index = batch.first_step_; index < batch.end_step_; ++index) {
      if (auto recorded = record_step(steps.at(index), facade, scope.cmd_, scope.cleanup_, info); !recorded) {
        return fail(recorded);
      }
    }
    return {};
  } else {
    status recorded{};
    std::size_t index{};
    auto record_one = [&](auto &step) -> void {
      if (recorded && index >= batch.first_step_ && index < batch.end_step_) {
        recorded = record_step(step, facade, scope.cmd_, scope.cleanup_, info);
      }
      ++index;
    };
    std::apply([&](auto &...step) -> void { (record_one(step), ...); }, steps);
    return recorded;
  }
}

[[nodiscard]] inline auto validate_execution_batches(execution_plan const &plan, std::size_t step_count) -> status
{
  if (plan.batches_.empty() && step_count != 0) { return fail(errc::invalid_argument, "invalid empty execution plan"); }
  std::size_t validated_step{};
  for (std::size_t batch_index{}; batch_index < plan.batches_.size(); ++batch_index) {
    auto const &batch = plan.batches_.at(batch_index);
    if (batch.first_step_ != validated_step || batch.end_step_ <= batch.first_step_ || batch.end_step_ > step_count) {
      return fail(errc::invalid_argument, "invalid execution batch");
    }
    validated_step = batch.end_step_;
    if (std::ranges::any_of(
          batch.predecessors_, [batch_index](std::size_t predecessor) -> bool { return predecessor >= batch_index; })) {
      return fail(errc::invalid_argument, "invalid execution dependency");
    }
  }
  if (validated_step != step_count) { return fail(errc::invalid_argument, "incomplete execution plan"); }
  return {};
}

[[nodiscard]] inline auto crosses_queue_families(execution_plan const &execution) -> bool
{
  for (std::size_t index = 1; index < execution.batches_.size(); ++index) {
    if (execution.batches_.at(index - 1).queue_.family_ != execution.batches_.at(index).queue_.family_) { return true; }
  }
  return false;
}

[[nodiscard]] inline auto terminal_batches(execution_plan const &plan) -> std::vector<std::size_t>
{
  std::vector<bool> has_successor(plan.batches_.size());
  for (auto const &batch : plan.batches_) {
    for (std::size_t const predecessor : batch.predecessors_) { has_successor.at(predecessor) = true; }
  }
  std::vector<std::size_t> terminals;
  for (std::size_t index{}; index < has_successor.size(); ++index) {
    if (!has_successor.at(index)) { terminals.push_back(index); }
  }
  return terminals;
}

template<class Step>
[[nodiscard]] auto declare_step_resources(Step &step,
  resource_state_tracker &tracker,
  std::size_t index,
  queue_ref queue,
  bool crosses_families) -> status
{
  if constexpr (requires { step.declare_resources(tracker, index, queue, crosses_families); }) {
    return step.declare_resources(tracker, index, queue, crosses_families);
  } else if constexpr (requires { step.resources_; }) {
    return tracker.use(step.resources_, index, queue.family_, queue.queue_);
  } else if constexpr (requires { step.declare_resources(tracker, index, queue); }) {
    if constexpr (requires { step.has_resource_declarations(); }) {
      if (!step.has_resource_declarations()) {
        return fail(errc::invalid_argument, "pass step lacks complete resource declarations");
      }
    } else if constexpr (requires { step.bind_.metadata_; }) {
      if (step.bind_.metadata_ != resource_metadata_state::complete) {
        return fail(errc::invalid_argument, "pass step lacks complete resource declarations");
      }
    } else if (crosses_families) {
      return fail(errc::unsupported, "cross-family pass steps require resource declarations");
    }
    return step.declare_resources(tracker, index, queue);
  } else {
    if (crosses_families) { return fail(errc::unsupported, "cross-family pass steps require resource declarations"); }
    return {};
  }
}

[[nodiscard]] inline auto declare_step_resources(dynamic_pass_step &step,
  resource_state_tracker &tracker,
  std::size_t index,
  queue_ref queue,
  bool crosses_families) -> status
{
  if (!step.has_resource_declarations() && (crosses_families || step.requires_complete_metadata())) {
    return fail(errc::invalid_argument, "pass step lacks complete resource declarations");
  }
  return step.declare_resources(tracker, index, queue, crosses_families);
}

template<class... Steps>
[[nodiscard]] auto declare_indexed_step(std::tuple<Steps...> &steps,
  resource_state_tracker &tracker,
  std::size_t index,
  queue_ref queue,
  bool crosses_families) -> status
{
  status declared{};
  std::size_t position{};
  std::apply(
    [&](auto &...step) -> void {
      [[maybe_unused]] auto declare_one = [&](auto &current) -> void {
        if (position == index) { declared = declare_step_resources(current, tracker, index, queue, crosses_families); }
        ++position;
      };
      (declare_one(step), ...);
    },
    steps);
  return declared;
}

template<class StepStorage>
[[nodiscard]] auto plan_resource_sync(execution_plan const &execution, StepStorage &steps) -> result<resource_sync_plan>
{
  resource_state_tracker tracker{ pass_step_count(steps) };
  bool const crosses_families = crosses_queue_families(execution);
  for (auto const &batch : execution.batches_) {
    for (std::size_t index = batch.first_step_; index < batch.end_step_; ++index) {
      status declared{};
      if constexpr (requires { steps.size(); }) {
        declared = declare_step_resources(steps.at(index), tracker, index, batch.queue_, crosses_families);
      } else {
        declared = declare_indexed_step(steps, tracker, index, batch.queue_, crosses_families);
      }
      if (!declared) { return fail(declared); }
    }
  }
  return std::move(tracker).finish();
}

[[nodiscard]] auto record_sync(context &facade,
  VkCommandBuffer cmd,
  std::vector<image_barrier_params> const &images,
  std::vector<buffer_barrier_params> const &buffers) -> status;

template<class StepStorage>
[[nodiscard]] auto record_sync_batch(context &facade,
  VkCommandBuffer cmd,
  pass_cleanup &cleanup,
  pass_recording_info const &info,
  execution_batch const &batch,
  resource_sync_plan const &sync,
  StepStorage &steps) -> status
{
  for (std::size_t index = batch.first_step_; index < batch.end_step_; ++index) {
    auto const &point = sync.steps_.at(index);
    VKEXEC_TRY(record_sync(facade, cmd, point.images_before_, point.buffers_before_));
    if constexpr (requires { steps.size(); }) {
      VKEXEC_TRY(record_step(steps.at(index), facade, cmd, cleanup, info));
    } else {
      status recorded{};
      std::size_t position{};
      std::apply(
        [&](auto &...step) -> void {
          [[maybe_unused]] auto record_one = [&](auto &current) -> void {
            if (position == index) { recorded = record_step(current, facade, cmd, cleanup, info); }
            ++position;
          };
          (record_one(step), ...);
        },
        steps);
      if (!recorded) { return unexpected(std::move(recorded.error())); }
    }
    VKEXEC_TRY(record_sync(facade, cmd, point.images_after_, point.buffers_after_));
  }
  return {};
}

[[nodiscard]] inline auto
  validate_presentation_image(resource_sync_plan const &sync, execution_plan const &plan, VkImage image) -> status
{
  if (image == VK_NULL_HANDLE) { return {}; }
  if (plan.batches_.empty()) { return fail(errc::invalid_argument, "presented image requires a final batch"); }
  bool saw_image{};
  for (auto const &use : sync.image_uses_) {
    if (use.image_ != image) { continue; }
    saw_image = true;
    constexpr std::uint32_t single_subresource = 1;
    if (use.range_.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || use.range_.baseMipLevel != 0
        || (use.range_.levelCount != single_subresource && use.range_.levelCount != VK_REMAINING_MIP_LEVELS)
        || use.range_.baseArrayLayer != 0
        || (use.range_.layerCount != single_subresource && use.range_.layerCount != VK_REMAINING_ARRAY_LAYERS)) {
      return fail(errc::invalid_argument, "presented image use must cover the swapchain color subresource");
    }
    if (use.step_ < plan.batches_.back().first_step_ || use.usage_ != image_usage::color_attachment
        || use.final_layout_ != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
      return fail(errc::invalid_argument,
        "presented image must be used as a color attachment only in the final batch and finish in present layout");
    }
  }
  if (!saw_image) { return fail(errc::invalid_argument, "presented image has no declared graph use"); }
  return {};
}

inline auto add_resource_dependencies(execution_plan &plan, resource_sync_plan const &sync) -> void
{
  if (sync.dependencies_.empty()) { return; }

  // Execution batches form a contiguous partition of the synchronization steps.
  std::vector<std::size_t> step_to_batch(sync.steps_.size());
  for (std::size_t batch_index{}; batch_index < plan.batches_.size(); ++batch_index) {
    auto const &batch = plan.batches_.at(batch_index);
    for (std::size_t step = batch.first_step_; step < batch.end_step_; ++step) { step_to_batch.at(step) = batch_index; }
  }

  for (auto const &[source, destination] : sync.dependencies_) {
    auto const source_batch = step_to_batch.at(source);
    auto const destination_batch = step_to_batch.at(destination);
    if (source_batch == destination_batch) { continue; }
    auto &incoming = plan.batches_.at(destination_batch).predecessors_;
    if (std::ranges::find(incoming, source_batch) == incoming.end()) { incoming.push_back(source_batch); }
  }
}

struct prepared_graph
{
  execution_plan execution_;
  resource_sync_plan synchronization_;
};

template<class Steps> [[nodiscard]] auto prepare_graph(execution_plan execution, Steps &steps) -> result<prepared_graph>
{
  VKEXEC_TRY(validate_execution_batches(execution, pass_step_count(steps)));
  auto sync = plan_resource_sync(execution, steps);
  if (!sync) { return fail(sync); }
  add_resource_dependencies(execution, *sync);
  return prepared_graph{ std::move(execution), expected_take(sync) };
}

template<class Steps>
[[nodiscard]] auto prepare_graph(context &ctx,
  Steps &steps,
  std::span<queue_affinity const> queues,
  std::span<std::vector<std::size_t> const> predecessors,
  queue_ref default_queue) -> result<prepared_graph>
{
  if (!context_access::state(ctx)) { return fail(errc::invalid_argument, "graph requires a context"); }
  auto execution = predecessors.empty() ? plan_execution(pass_step_count(steps), queues, default_queue)
                                        : plan_dag(queues, predecessors, default_queue);
  if (!execution) { return fail(execution); }
  return prepare_graph(expected_take(execution), steps);
}

template<class Steps>
[[nodiscard]] auto record_external(context &ctx,
  VkCommandBuffer cmd,
  queue_ref queue,
  prepared_graph const &plan,
  Steps &steps,
  pass_cleanup &cleanup) -> status
{
  VKEXEC_TRY(validate_execution_batches(plan.execution_, pass_step_count(steps)));
  if (cmd == VK_NULL_HANDLE || queue.queue_ == VK_NULL_HANDLE || queue.family_ == VK_QUEUE_FAMILY_IGNORED) {
    return fail(errc::invalid_argument, "external recording requires a command buffer and queue");
  }
  if (plan.synchronization_.steps_.size() != pass_step_count(steps)) {
    return fail(errc::invalid_argument, "invalid synchronization plan");
  }
  for (auto const &batch : plan.execution_.batches_) {
    if (!same_queue(batch.queue_, queue)) { return fail(errc::unsupported, "external recording requires one queue"); }
  }
  auto const info = recording_info(queue);
  for (auto const &batch : plan.execution_.batches_) {
    VKEXEC_TRY(record_sync_batch(ctx, cmd, cleanup, info, batch, plan.synchronization_, steps));
  }
  return {};
}

template<class StepStorage>
[[nodiscard]] auto record_execution(context_handle const &state,
  prepared_graph const &prepared,
  StepStorage &steps,
  VkImage presentation_image = VK_NULL_HANDLE) -> result<std::vector<submit_scope>>
{
  if (!state) { return fail(errc::invalid_argument, "pass graph requires a context"); }
  auto const &plan = prepared.execution_;
  auto const &synchronization = prepared.synchronization_;
  VKEXEC_TRY(validate_presentation_image(synchronization, plan, presentation_image));
  auto facade = context_access::facade(state);
  std::vector<submit_scope> scopes;
  scopes.reserve(plan.batches_.empty() ? std::size_t{ 1 } : plan.batches_.size());
  for (auto const &batch : plan.batches_) {
    auto opened = submit_scope::open(facade, batch.queue_);
    if (!opened) { return fail(opened); }
    scopes.push_back(expected_take(opened));
    auto &scope = scopes.back();
    auto recorded = record_sync_batch(
      facade, scope.cmd_, scope.cleanup_, recording_info(scope.queue_), batch, synchronization, steps);
    if (!recorded) { return fail(recorded); }
    if (auto ended = scope.end_recording(); !ended) { return fail(ended); }
  }
  if (scopes.empty()) {
    auto opened = submit_scope::open(facade);
    if (!opened) { return fail(opened); }
    scopes.push_back(expected_take(opened));
    if (auto ended = scopes.back().end_recording(); !ended) { return fail(ended); }
  }
  return scopes;
}

// Compatibility entry point for internal callers with an existing execution plan.
template<class Steps>
[[nodiscard]] auto record_execution(context_handle const &state,
  execution_plan &plan,
  Steps &steps,
  VkImage presentation_image = VK_NULL_HANDLE) -> result<std::vector<submit_scope>>
{
  if (!state) { return fail(errc::invalid_argument, "pass graph requires a context"); }
  auto prepared = prepare_graph(plan, steps);
  if (!prepared) { return fail(prepared); }
  plan = prepared->execution_;
  return record_execution(state, *prepared, steps, presentation_image);
}

template<class... Steps> auto run_after_gpu(std::tuple<Steps...> &steps) -> status
{
  status outcome{};
  std::apply(
    [&outcome](
      auto &...step) -> void { ((outcome ? static_cast<void>(outcome = detail::run_after_gpu(step)) : void()), ...); },
    steps);
  return outcome;
}

inline auto run_after_gpu(std::vector<dynamic_pass_step> &steps) -> status
{
  for (auto &step : steps) { VKEXEC_TRY(step.after_gpu()); }
  return {};
}

template<class... Steps> auto commit_after_gpu(std::tuple<Steps...> &steps) -> void
{
  std::apply([](auto &...step) -> void { (detail::commit_after_gpu(step), ...); }, steps);
}

inline auto commit_after_gpu(std::vector<dynamic_pass_step> &steps) -> void
{
  for (auto &step : steps) { step.commit_after_gpu(); }
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_EXECUTION_HPP
