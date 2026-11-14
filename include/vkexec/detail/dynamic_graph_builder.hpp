#ifndef VKEXEC_DETAIL_DYNAMIC_GRAPH_BUILDER_HPP
#define VKEXEC_DETAIL_DYNAMIC_GRAPH_BUILDER_HPP

// Implementation section included by pass.hpp after dynamic_graph_sender.

namespace vkexec {

/** Mutable CPU-side DAG description. build() consumes it into a sender.
 * Neither construction nor build() records or submits Vulkan work.
 */
class dynamic_graph_builder
{
public:
  explicit dynamic_graph_builder(scheduler sched) noexcept : state_(detail::scheduler_access::state(sched)) {}
  dynamic_graph_builder(dynamic_graph_builder &&) noexcept = default;
  auto operator=(dynamic_graph_builder &&) noexcept -> dynamic_graph_builder & = default;
  dynamic_graph_builder(dynamic_graph_builder const &) = delete;
  auto operator=(dynamic_graph_builder const &) -> dynamic_graph_builder & = delete;

  auto reserve(std::size_t count) -> void
  {
    steps_.reserve(count);
    step_queues_.reserve(count);
    step_predecessors_.reserve(count);
  }

  //! Sets the queue affinity of subsequently appended pass steps.
  auto append_queue(queue_ref queue) -> dynamic_graph_builder &
  {
    current_queue_ = queue;
    return *this;
  }

  //! Lowers and appends one primitive semantic pass operation to this runtime graph.
  template<class Tag, class Data>
    requires requires(Tag tag, Data &&data, scheduler_env const &env) {
      lower_vkexec_pass_step(tag, std::move(data), env);
    }
  auto append(detail::expr_closure<Tag, Data> operation) -> dynamic_graph_builder &;

  //! Adds a node after explicit predecessors. An empty span starts a branch.
  template<class Tag, class Data>
    requires requires(Tag tag, Data &&data, scheduler_env const &env) {
      lower_vkexec_pass_step(tag, std::move(data), env);
    }
  [[nodiscard]] auto append_after(std::span<std::size_t const> predecessors, detail::expr_closure<Tag, Data> operation)
    -> std::size_t;

  auto append(detail::expr_closure<detail::on_queue_t, queue_ref> operation) -> dynamic_graph_builder &
  { return append_queue(operation.data_); }

  //! Adds a sequential node and returns its index.
  template<class Tag, class Data>
    requires requires(Tag tag, Data &&data, scheduler_env const &env) {
      lower_vkexec_pass_step(tag, std::move(data), env);
    }
  [[nodiscard]] auto add(detail::expr_closure<Tag, Data> operation) -> std::size_t
  {
    auto const node = steps_.size();
    append(std::move(operation));
    return node;
  }

  template<class Tag, class Data>
    requires requires(Tag tag, Data &&data, scheduler_env const &env) {
      lower_vkexec_pass_step(tag, std::move(data), env);
    }
  [[nodiscard]] auto add_after(std::initializer_list<std::size_t> predecessors,
    detail::expr_closure<Tag, Data> operation) -> std::size_t
  {
    return append_after(
      std::span<std::size_t const>{ predecessors.begin(), predecessors.size() }, std::move(operation));
  }

  template<class Tag, class Data>
    requires requires(Tag tag, Data &&data, scheduler_env const &env) {
      lower_vkexec_pass_step(tag, std::move(data), env);
    }
  [[nodiscard]] auto add_after(std::span<std::size_t const> predecessors, detail::expr_closure<Tag, Data> operation)
    -> std::size_t
  { return append_after(predecessors, std::move(operation)); }

  [[nodiscard]] auto build() && noexcept -> dynamic_graph_sender
  {
    dynamic_graph_sender graph{ std::move(state_) };
    graph.steps_ = std::move(steps_);
    graph.step_queues_ = std::move(step_queues_);
    graph.step_predecessors_ = std::move(step_predecessors_);
    graph.current_queue_ = current_queue_;
    return graph;
  }

private:
  auto reserve_for_append() -> void
  {
    auto const next = steps_.size() + std::size_t{ 1 };
    auto const capacity =
      steps_.capacity() >= next ? steps_.capacity() : steps_.size() + std::max(steps_.size() / 2, std::size_t{ 1 });
    reserve(capacity);
  }

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return { .state_ = state_ }; }
  detail::context_handle state_;
  dynamic_graph_sender::step_storage_t steps_;
  std::vector<queue_affinity> step_queues_;
  std::vector<std::vector<std::size_t>> step_predecessors_;
  queue_affinity current_queue_;
};

}// namespace vkexec

#endif// VKEXEC_DETAIL_DYNAMIC_GRAPH_BUILDER_HPP
