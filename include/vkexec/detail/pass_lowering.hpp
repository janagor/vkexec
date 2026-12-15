#ifndef VKEXEC_DETAIL_PASS_LOWERING_HPP
#define VKEXEC_DETAIL_PASS_LOWERING_HPP

#include <vkexec/detail/recording_sender.hpp>

#include <exec/env.hpp>

#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace vkexec::detail {

template<class Pred, static_pass_step... Steps> struct pass_chain
{
  Pred pred_;
  std::tuple<Steps...> steps_;
};

template<class Pred, class... Steps>
[[nodiscard]] auto collect_pass_chain(Pred &&pred, Steps &&...steps)
  -> pass_chain<std::decay_t<Pred>, std::decay_t<Steps>...>
{ return { .pred_ = std::forward<Pred>(pred), .steps_ = std::tuple{ std::forward<Steps>(steps)... } }; }

template<static_pass_step Step, class Child, class... Steps>
// The expression is moved out member by member.
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto collect_pass_chain(recording_expression<Step, Child> &&expr, Steps &&...steps)
{ return collect_pass_chain(std::move(expr.child_), std::move(expr.step_), std::forward<Steps>(steps)...); }

template<static_pass_step... Steps> struct materialize_pass_sequence_fn
{
  queue_context *state_;
  std::tuple<Steps...> steps_;

  template<class... Values> [[nodiscard]] auto operator()(Values &&.../*values*/) -> pass_sequence_sender<Steps...>
  { return { .state_ = state_, .steps_ = std::move(steps_) }; }
};

template<vkexec_predecessor Pred, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<Pred, Steps...> &&chain) -> decltype(exec::write_attrs(
  stdexec::let_value(std::declval<Pred>(), std::declval<materialize_pass_sequence_fn<Steps...>>()),
  scheduler_env{}))
{
  scheduler const sched = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(chain.pred_));
  auto attrs = scheduler_env{ .state_ = scheduler_access::state(sched) };
  auto work = stdexec::let_value(std::move(chain.pred_),
    materialize_pass_sequence_fn<Steps...>{ .state_ = attrs.state_, .steps_ = std::move(chain.steps_) });
  return exec::write_attrs(std::move(work), std::move(attrs));
}

template<static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<schedule_sender, Steps...> &&chain)
  -> pass_sequence_sender<Steps...>
{ return { .state_ = chain.pred_.state_, .steps_ = std::move(chain.steps_) }; }

template<static_pass_step... Old, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<pass_sequence_sender<Old...>, Steps...> &&chain)
  -> pass_sequence_sender<Old..., Steps...>
{
  return { .state_ = chain.pred_.state_,
    .steps_ = std::tuple_cat(std::move(chain.pred_.steps_), std::move(chain.steps_)) };
}

template<static_pass_step Step, class Child, class Env>
[[nodiscard]] auto lower_recording(recording_expression<Step, Child> expr, Env const & /*env*/)
  -> decltype(materialize_pass_chain(collect_pass_chain(std::move(expr))))
{
  auto chain = collect_pass_chain(std::move(expr));
  using values = stdexec::value_types_of_t<decltype(chain.pred_), Env, std::tuple, std::variant>;
  static_assert(std::same_as<values, std::variant<std::tuple<>>>,
    "vkexec::record requires a Vulkan predecessor completing with set_value(). Use let_value for upstream values.");
  return materialize_pass_chain(std::move(chain));
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_LOWERING_HPP
