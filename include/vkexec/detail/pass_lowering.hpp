#ifndef VKEXEC_DETAIL_PASS_LOWERING_HPP
#define VKEXEC_DETAIL_PASS_LOWERING_HPP

// Implementation tail included by pass.hpp after the pass sender and step types
// are complete. This header is intentionally not a standalone public include.

#include <cassert>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vkexec::detail {

template<class Pred, static_pass_step... Steps> struct pass_chain
{
  Pred pred_;
  std::tuple<Steps...> steps_;
  std::vector<queue_affinity> step_queues_;
  std::vector<std::vector<std::size_t>> step_predecessors_;
  std::vector<std::size_t> frontier_;
  std::size_t base_index_{};
  bool dag_mode_{};
  queue_affinity current_queue_;
};

struct pass_fragment_root
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t()>;
  std::vector<std::size_t> frontier_;
  std::size_t base_index_{};
  queue_affinity current_queue_;

  [[nodiscard]] static auto get_env() noexcept -> scheduler_env { return {}; }
};

[[nodiscard]] inline auto graph_frontier(std::size_t count, std::vector<std::vector<std::size_t>> const &predecessors)
  -> std::vector<std::size_t>
{
  if (count == 0) { return {}; }
  if (predecessors.empty()) { return { count - std::size_t{ 1 } }; }

  std::vector<bool> has_successor(count);
  for (auto const &incoming : predecessors) {
    for (auto const index : incoming) { has_successor.at(index) = true; }
  }
  std::vector<std::size_t> frontier;
  for (std::size_t index{}; index < count; ++index) {
    if (!has_successor.at(index)) { frontier.push_back(index); }
  }
  return frontier;
}

template<class Env>
[[nodiscard]] auto collect_pass_chain(pass_fragment_root const &root, Env const & /*env*/)
  -> pass_chain<pass_fragment_root>
{
  return { .pred_ = {},
    .steps_ = {},
    .step_queues_ = {},
    .step_predecessors_ = {},
    .frontier_ = root.frontier_,
    .base_index_ = root.base_index_,
    .dag_mode_ = true,
    .current_queue_ = root.current_queue_ };
}

template<class Pred, class Env>
  requires(!std::same_as<std::remove_cvref_t<Pred>, pass_fragment_root>)
[[nodiscard]] auto collect_pass_chain(Pred &&pred, Env const & /*env*/) -> pass_chain<std::decay_t<Pred>>
{
  if constexpr (is_pass_graph_sender_v<Pred>) {
    queue_affinity const queue = pred.current_queue_;
    auto const count = pass_step_count(pred.steps_);
    auto const dag_mode = !pred.step_predecessors_.empty();
    auto frontier = graph_frontier(count, pred.step_predecessors_);
    return { .pred_ = std::forward<Pred>(pred),
      .steps_ = {},
      .step_queues_ = {},
      .step_predecessors_ = {},
      .frontier_ = std::move(frontier),
      .base_index_ = count,
      .dag_mode_ = dag_mode,
      .current_queue_ = queue };
  } else {
    return { .pred_ = std::forward<Pred>(pred),
      .steps_ = {},
      .step_queues_ = {},
      .step_predecessors_ = {},
      .frontier_ = {},
      .base_index_ = 0,
      .dag_mode_ = false,
      .current_queue_ = {} };
  }
}

template<class Pred, static_pass_step... Steps, static_pass_step Step>
[[nodiscard]] auto append_lowered_step(pass_chain<Pred, Steps...> chain, Step step) -> pass_chain<Pred, Steps..., Step>
{
  auto const index = chain.base_index_ + sizeof...(Steps);
  if (chain.dag_mode_) { chain.step_predecessors_.push_back(chain.frontier_); }
  chain.frontier_.clear();
  chain.frontier_.push_back(index);
  chain.step_queues_.push_back(chain.current_queue_);
  return std::apply(
    [&chain, &step](Steps &&...old) -> pass_chain<Pred, Steps..., Step> {
      return { .pred_ = std::move(chain.pred_),
        .steps_ = { std::move(old)..., std::move(step) },
        .step_queues_ = std::move(chain.step_queues_),
        .step_predecessors_ = std::move(chain.step_predecessors_),
        .frontier_ = std::move(chain.frontier_),
        .base_index_ = chain.base_index_,
        .dag_mode_ = chain.dag_mode_,
        .current_queue_ = chain.current_queue_ };
    },
    std::move(chain.steps_));
}

template<class Sender, class Env>
  requires(!is_sender_expr_v<Sender>)
[[nodiscard]] auto normalize_vkexec_expression(Sender sender, Env const & /*env*/) -> Sender
{ return sender; }

// Expand composite semantic operations before collecting primitive pass steps,
// so a composite cannot become a submission boundary inside a larger chain.
template<class Tag, class Data, class Child, class Env>
  requires(std::same_as<Tag, on_queue_t> || std::same_as<Tag, when_all_t>
            || requires(Tag tag, Data &&data, Env const &env) { lower_vkexec_pass_step(tag, std::move(data), env); })
          && (!requires(Tag tag, Data &&data, Child &&child, Env const &env) {
               lower_vkexec_expression(tag, std::move(data), std::move(child), env);
             })
[[nodiscard]] auto normalize_vkexec_expression(sender_expr<Tag, Data, Child> expr, Env const &env)
  -> decltype(make_sender_expr(std::move(expr.tag_),
    std::move(expr.data_),
    normalize_vkexec_expression(std::move(expr.child_), env)))
{
  auto child = normalize_vkexec_expression(std::move(expr.child_), env);
  return make_sender_expr(std::move(expr.tag_), std::move(expr.data_), std::move(child));
}

template<class Tag, class Data, class Child, class Env>
using lowered_vkexec_expression_t = decltype(lower_vkexec_expression(std::declval<Tag>(),
  std::declval<Data>(),
  std::declval<Child>(),
  std::declval<Env const &>()));

template<class Tag, class Data, class Child, class Env>
  requires requires { typename lowered_vkexec_expression_t<Tag, Data &&, Child &&, Env>; }
           && std::same_as<std::remove_cvref_t<lowered_vkexec_expression_t<Tag, Data &&, Child &&, Env>>,
             sender_expr<Tag, Data, Child>>
[[nodiscard]] auto normalize_vkexec_expression(sender_expr<Tag, Data, Child> expr, Env const & /*env*/)
  -> sender_expr<Tag, Data, Child>
{
  using lowered_t = lowered_vkexec_expression_t<Tag, Data &&, Child &&, Env>;
  static_assert(!std::same_as<std::remove_cvref_t<lowered_t>, sender_expr<Tag, Data, Child>>,
    "lower_vkexec_expression must make structural progress");
  return expr;
}

template<class Tag, class Data, class Child, class Env>
  requires requires { typename lowered_vkexec_expression_t<Tag, Data &&, Child &&, Env>; }
           && (!std::same_as<std::remove_cvref_t<lowered_vkexec_expression_t<Tag, Data &&, Child &&, Env>>,
             sender_expr<Tag, Data, Child>>)
[[nodiscard]] auto normalize_vkexec_expression(sender_expr<Tag, Data, Child> expr, Env const &env)
  -> decltype(normalize_vkexec_expression(
    lower_vkexec_expression(std::move(expr.tag_), std::move(expr.data_), std::move(expr.child_), env),
    env))
{
  auto lowered = lower_vkexec_expression(std::move(expr.tag_), std::move(expr.data_), std::move(expr.child_), env);
  return normalize_vkexec_expression(std::move(lowered), env);
}

template<std::size_t index = 0, class Chain, class Branches, class Env>
[[nodiscard]] auto
  collect_pass_branches(Chain chain, Branches &branches, std::vector<std::size_t> const &incoming, Env const &env);

template<class Tag, class Data, class Child, class Env>
  requires(std::same_as<Tag, on_queue_t> || std::same_as<Tag, when_all_t>
           || requires(Tag tag, Data &&data, Env const &env) { lower_vkexec_pass_step(tag, std::move(data), env); })
// NOLINTNEXTLINE(performance-unnecessary-value-param) -- child and data may be move-only
[[nodiscard]] auto collect_pass_chain(sender_expr<Tag, Data, Child> expr, Env const &env)
{
  auto chain = collect_pass_chain(std::move(expr.child_), env);
  if constexpr (std::same_as<Tag, on_queue_t>) {
    chain.current_queue_ = expr.data_;
    return chain;
  } else if constexpr (std::same_as<Tag, when_all_t>) {
    if (!chain.dag_mode_) {
      for (std::size_t index{}; index < std::tuple_size_v<decltype(chain.steps_)>; ++index) {
        std::vector<std::size_t> incoming;
        if (chain.base_index_ + index != 0) { incoming.push_back(chain.base_index_ + index - std::size_t{ 1 }); }
        chain.step_predecessors_.push_back(std::move(incoming));
      }
      chain.dag_mode_ = true;
    }
    auto const incoming = chain.frontier_;
    chain.frontier_.clear();
    return collect_pass_branches(std::move(chain), expr.data_.branches_, incoming, env);
  } else {
    auto step = lower_vkexec_pass_step(std::move(expr.tag_), std::move(expr.data_), env);
    return append_lowered_step(std::move(chain), std::move(step));
  }
}

template<class Pred, static_pass_step... Existing, static_pass_step... Added>
[[nodiscard]] auto merge_pass_branch(pass_chain<Pred, Existing...> chain,
  pass_chain<pass_fragment_root, Added...> branch) -> pass_chain<Pred, Existing..., Added...>
{
  static_assert(sizeof...(Added) != 0, "when_all branches must contain at least one pass");
  chain.step_queues_.insert(chain.step_queues_.end(), branch.step_queues_.begin(), branch.step_queues_.end());
  chain.step_predecessors_.insert(chain.step_predecessors_.end(),
    std::make_move_iterator(branch.step_predecessors_.begin()),
    std::make_move_iterator(branch.step_predecessors_.end()));
  chain.frontier_.insert(chain.frontier_.end(), branch.frontier_.begin(), branch.frontier_.end());
  return { .pred_ = std::move(chain.pred_),
    .steps_ = std::tuple_cat(std::move(chain.steps_), std::move(branch.steps_)),
    .step_queues_ = std::move(chain.step_queues_),
    .step_predecessors_ = std::move(chain.step_predecessors_),
    .frontier_ = std::move(chain.frontier_),
    .base_index_ = chain.base_index_,
    .dag_mode_ = true,
    .current_queue_ = chain.current_queue_ };
}

template<std::size_t index, class Chain, class Branches, class Env>
[[nodiscard]] auto
  collect_pass_branches(Chain chain, Branches &branches, std::vector<std::size_t> const &incoming, Env const &env)
{
  if constexpr (index == std::tuple_size_v<Branches>) {
    return chain;
  } else {
    auto root = pass_fragment_root{ .frontier_ = incoming,
      .base_index_ = chain.base_index_ + std::tuple_size_v<decltype(chain.steps_)>,
      .current_queue_ = chain.current_queue_ };
    auto expression = std::move(std::get<index>(branches))(std::move(root));
    auto normalized = normalize_vkexec_expression(std::move(expression), env);
    auto branch = collect_pass_chain(std::move(normalized), env);
    auto merged = merge_pass_branch(std::move(chain), std::move(branch));
    return collect_pass_branches<index + std::size_t{ 1 }>(std::move(merged), branches, incoming, env);
  }
}

template<static_pass_step... Steps> struct materialize_pass_graph_fn
{
  context_handle state_;
  std::tuple<Steps...> steps_;
  std::vector<queue_affinity> step_queues_;
  std::vector<std::vector<std::size_t>> step_predecessors_;
  queue_affinity current_queue_;

  template<class... Values> [[nodiscard]] auto operator()(Values &&.../*values*/) -> pass_graph_sender<Steps...>
  {
    return { .state_ = std::move(state_),
      .steps_ = std::move(steps_),
      .step_queues_ = std::move(step_queues_),
      .step_predecessors_ = std::move(step_predecessors_),
      .presentation_ = std::nullopt,
      .current_queue_ = current_queue_ };
  }
};

template<vkexec_predecessor Pred, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<Pred, Steps...> &&chain)
  -> decltype(stdexec::let_value(std::declval<Pred>(), std::declval<materialize_pass_graph_fn<Steps...>>()))
{
  scheduler const sched = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(chain.pred_));
  auto state = scheduler_access::state(sched);
  return stdexec::let_value(std::move(chain.pred_),
    materialize_pass_graph_fn<Steps...>{ .state_ = std::move(state),
      .steps_ = std::move(chain.steps_),
      .step_queues_ = std::move(chain.step_queues_),
      .step_predecessors_ = std::move(chain.step_predecessors_),
      .current_queue_ = chain.current_queue_ });
}

template<static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<schedule_sender, Steps...> &&chain) -> pass_graph_sender<Steps...>
{
  return { .state_ = std::move(chain.pred_.state_),
    .steps_ = std::move(chain.steps_),
    .step_queues_ = std::move(chain.step_queues_),
    .step_predecessors_ = std::move(chain.step_predecessors_),
    .presentation_ = std::nullopt,
    .current_queue_ = chain.current_queue_ };
}

template<static_pass_step... Old, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<pass_graph_sender<Old...>, Steps...> &&chain)
  -> pass_graph_sender<Old..., Steps...>
{
  auto state = std::move(chain.pred_.state_);
  auto queues = std::move(chain.pred_.step_queues_);
  auto predecessors = std::move(chain.pred_.step_predecessors_);
  assert(queues.empty() || queues.size() == sizeof...(Old));
  if (queues.empty()) { queues.resize(sizeof...(Old)); }
  queues.insert(queues.end(), chain.step_queues_.begin(), chain.step_queues_.end());
  if (chain.dag_mode_) {
    if (predecessors.empty()) {
      predecessors.resize(sizeof...(Old));
      for (std::size_t index{ 1 }; index < sizeof...(Old); ++index) {
        predecessors.at(index).push_back(index - std::size_t{ 1 });
      }
    }
    predecessors.insert(predecessors.end(),
      std::make_move_iterator(chain.step_predecessors_.begin()),
      std::make_move_iterator(chain.step_predecessors_.end()));
  }
  return { .state_ = std::move(state),
    .steps_ = std::tuple_cat(std::move(chain.pred_.steps_), std::move(chain.steps_)),
    .step_queues_ = std::move(queues),
    .step_predecessors_ = std::move(predecessors),
    .presentation_ = std::move(chain.pred_.presentation_),
    .current_queue_ = chain.current_queue_ };
}

template<static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<dynamic_pass_graph_sender, Steps...> &&chain)
  -> dynamic_pass_graph_sender
{
  assert(chain.pred_.step_queues_.empty() || chain.pred_.step_queues_.size() == chain.pred_.steps_.size());
  if (chain.pred_.step_queues_.empty()) { chain.pred_.step_queues_.resize(chain.pred_.steps_.size()); }
  if constexpr (sizeof...(Steps) != 0) {
    if (chain.dag_mode_) {
      if (chain.pred_.step_predecessors_.empty()) {
        chain.pred_.step_predecessors_.resize(chain.pred_.steps_.size());
        for (std::size_t index{ 1 }; index < chain.pred_.steps_.size(); ++index) {
          chain.pred_.step_predecessors_.at(index).push_back(index - std::size_t{ 1 });
        }
      }
      chain.pred_.step_predecessors_.insert(chain.pred_.step_predecessors_.end(),
        std::make_move_iterator(chain.step_predecessors_.begin()),
        std::make_move_iterator(chain.step_predecessors_.end()));
    }
    std::apply([&chain](Steps &&...step) -> void { (chain.pred_.steps_.emplace_back(std::move(step)), ...); },
      std::move(chain.steps_));
  }
  chain.pred_.step_queues_.insert(chain.pred_.step_queues_.end(), chain.step_queues_.begin(), chain.step_queues_.end());
  chain.pred_.current_queue_ = chain.current_queue_;
  return std::move(chain.pred_);
}

template<class Step, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(raw_pass_step_t /*tag*/, raw_pass_step_data<Step> data, Env const & /*env*/)
  -> Step
{ return std::move(data.step_); }

template<class Uses, class Record, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(custom_pass_t /*tag*/,
  custom_pass_data<Uses, Record> data,
  Env const & /*env*/) -> custom_pass_step<Uses, Record>
{ return { .resources_ = std::move(data.resources_), .record_fn_ = std::move(data.record_fn_) }; }

template<push_constant_type Push, dispatch_kind Dispatch, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(compute_pass_t /*tag*/,
  compute_pass_data<Push, Dispatch> data,
  Env const & /*env*/) -> compute_pass_step<Push, Dispatch>
{ return { .bind_ = std::move(data.bind_), .push_ = std::move(data.push_), .dispatch_info_ = data.dispatch_info_ }; }

template<class Tag, class Data, class Child, class Env>
[[nodiscard]] auto lower_vkexec_sender(stdexec::set_value_t /*tag*/, sender_expr<Tag, Data, Child> expr, Env const &env)
  -> decltype(materialize_pass_chain(collect_pass_chain(normalize_vkexec_expression(std::move(expr), env), env)))
{
  auto normalized = normalize_vkexec_expression(std::move(expr), env);
  return materialize_pass_chain(collect_pass_chain(std::move(normalized), env));
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_LOWERING_HPP
