#ifndef VKEXEC_TEST_GRAPH_SUBMISSION_REFERENCE_HPP
#define VKEXEC_TEST_GRAPH_SUBMISSION_REFERENCE_HPP

#include <vkexec/detail/graph_submission_sync.hpp>

#include <algorithm>
#include <cstdint>

namespace vkexec::test {

struct reference_submission_edge
{
  std::size_t source_{};
  std::size_t destination_{};
  VkSemaphore semaphore_{ VK_NULL_HANDLE };
};

[[nodiscard]] inline auto reference_submission_edges(detail::execution_plan const &plan,
  std::span<VkSemaphore const> semaphores,
  bool timeline) -> std::vector<reference_submission_edge>
{
  std::vector<reference_submission_edge> edges;
  for (std::size_t destination{}; destination < plan.batches_.size(); ++destination) {
    for (auto const source : plan.batches_.at(destination).predecessors_) {
      edges.push_back(reference_submission_edge{ .source_ = source,
        .destination_ = destination,
        .semaphore_ = semaphores.subspan(timeline ? source : edges.size()).front() });
    }
  }
  return edges;
}

// Edge-scanning algorithm, retained only as a benchmark/test oracle.
[[nodiscard]] inline auto reference_batch_sync(detail::execution_plan const &plan,
  std::span<VkSemaphore const> semaphores,
  bool timeline,
  semaphore_submit const *presentation_wait = nullptr,
  semaphore_submit const *presentation_signal = nullptr) -> detail::prepared_batch_sync
{
  auto const edges = reference_submission_edges(plan, semaphores, timeline);
  detail::prepared_batch_sync result;
  for (std::size_t batch{}; batch < plan.batches_.size(); ++batch) {
    result.wait_offsets_.push_back(result.waits_.size());
    result.signal_offsets_.push_back(result.signals_.size());
    std::vector<semaphore_submit> waits;
    std::vector<semaphore_submit> signals;
    for (auto const &dependency : edges) {
      if (dependency.destination_ == batch) {
        waits.push_back(semaphore_submit{ .semaphore_ = dependency.semaphore_,
          .value_ = timeline ? detail::graph_timeline_signal_value : std::uint64_t{} });
      }
      if (!timeline && dependency.source_ == batch) {
        signals.push_back(semaphore_submit{ .semaphore_ = dependency.semaphore_ });
      }
    }
    if (timeline && std::ranges::any_of(edges, [batch](reference_submission_edge const &dependency) -> bool {
          return dependency.source_ == batch;
        })) {
      signals.push_back(semaphore_submit{
        .semaphore_ = semaphores.subspan(batch).front(), .value_ = detail::graph_timeline_signal_value });
    }
    if (batch + std::size_t{ 1 } == plan.batches_.size()) {
      if (presentation_wait != nullptr) { waits.push_back(*presentation_wait); }
      if (presentation_signal != nullptr) { signals.push_back(*presentation_signal); }
    }
    result.waits_.insert(result.waits_.end(), waits.begin(), waits.end());
    result.signals_.insert(result.signals_.end(), signals.begin(), signals.end());
  }
  result.wait_offsets_.push_back(result.waits_.size());
  result.signal_offsets_.push_back(result.signals_.size());
  return result;
}

enum class submission_shape : std::uint8_t { linear, independent, fork_join, dense, fan_in, mixed_queue };

[[nodiscard]] inline auto submission_plan(std::size_t count, submission_shape shape) -> detail::execution_plan
{
  detail::execution_plan plan;
  constexpr std::size_t queue_count = 2;
  for (std::size_t batch{}; batch < count; ++batch) {
    detail::execution_batch next;
    next.first_step_ = batch;
    next.end_step_ = batch + std::size_t{ 1 };
    if (shape == submission_shape::mixed_queue) {
      next.queue_.family_ = static_cast<std::uint32_t>(batch % queue_count);
    }
    if (batch != 0) {
      if (shape == submission_shape::linear || shape == submission_shape::mixed_queue) {
        next.predecessors_.push_back(batch - std::size_t{ 1 });
      } else if (shape == submission_shape::dense
                 || ((shape == submission_shape::fan_in || shape == submission_shape::fork_join)
                     && batch + std::size_t{ 1 } == count)) {
        for (std::size_t source{}; source < batch; ++source) { next.predecessors_.push_back(source); }
      } else if (shape == submission_shape::fork_join) {
        next.predecessors_.push_back(std::size_t{});
      }
    }
    plan.batches_.push_back(std::move(next));
  }
  return plan;
}

}// namespace vkexec::test

#endif// VKEXEC_TEST_GRAPH_SUBMISSION_REFERENCE_HPP
