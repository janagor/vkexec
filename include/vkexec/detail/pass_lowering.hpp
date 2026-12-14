#ifndef VKEXEC_DETAIL_PASS_LOWERING_HPP
#define VKEXEC_DETAIL_PASS_LOWERING_HPP

// Implementation tail included by pass.hpp after the pass sender and step types
// are complete. This header is intentionally not a standalone public include.

#include <exec/env.hpp>

#include <cassert>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace vkexec::detail {

template<class Pred, static_pass_step... Steps> struct pass_chain
{
  Pred pred_;
  std::tuple<Steps...> steps_;
  queue_affinity queue_;
};

template<class Pred, class Env>
[[nodiscard]] auto collect_pass_chain(Pred &&pred, Env const & /*env*/) -> pass_chain<std::decay_t<Pred>>
{
  queue_affinity const queue = [&]() -> queue_affinity {
    if constexpr (is_pass_sequence_sender_v<Pred> || std::same_as<std::remove_cvref_t<Pred>, schedule_sender>) {
      return pred.queue_;
    } else if constexpr (vkexec_predecessor<Pred>) {
      return scheduler_access::queue(stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(pred)));
    }
    return {};
  }();
  return { .pred_ = std::forward<Pred>(pred), .steps_ = {}, .queue_ = queue };
}

template<class Pred, static_pass_step... Steps, static_pass_step Step>
[[nodiscard]] auto append_lowered_step(pass_chain<Pred, Steps...> chain, Step step) -> pass_chain<Pred, Steps..., Step>
{
  return { .pred_ = std::move(chain.pred_),
    .steps_ = std::tuple_cat(std::move(chain.steps_), std::tuple<Step>{ std::move(step) }),
    .queue_ = chain.queue_ };
}

template<class Sender, class Env>
  requires(!is_sender_expr_v<Sender>)
[[nodiscard]] auto normalize_vkexec_expression(Sender sender, Env const & /*env*/) -> Sender
{ return sender; }

// Expand composite semantic operations before collecting primitive pass steps,
// so a composite cannot become a submission boundary inside a larger chain.
template<class Tag, class Data, class Child, class Env>
  requires(std::same_as<Tag, on_queue_t>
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

template<class Tag, class Data, class Child, class Env>
  requires(std::same_as<Tag, on_queue_t>
           || requires(Tag tag, Data &&data, Env const &env) { lower_vkexec_pass_step(tag, std::move(data), env); })
// NOLINTNEXTLINE(performance-unnecessary-value-param) -- child and data may be move-only
[[nodiscard]] auto collect_pass_chain(sender_expr<Tag, Data, Child> expr, Env const &env)
{
  auto chain = collect_pass_chain(std::move(expr.child_), env);
  if constexpr (std::same_as<Tag, on_queue_t>) {
    static_assert(std::tuple_size_v<decltype(chain.steps_)> == 0, "on_queue must precede the first pass in a sequence");
    if constexpr (is_pass_sequence_sender_v<decltype(chain.pred_)>) {
      static_assert(
        std::tuple_size_v<decltype(chain.pred_.steps_)> == 0, "on_queue must precede the first pass in a sequence");
    }
    chain.queue_ = expr.data_;
    return chain;
  } else {
    if constexpr (std::same_as<Tag, native_record_t>) {
      using pred_t = decltype(chain.pred_);
      using values_t = stdexec::value_types_of_t<pred_t, Env, std::tuple, std::variant>;
      static_assert(std::same_as<values_t, std::variant<std::tuple<>>>,
        "vkexec::record requires a Vulkan predecessor completing with set_value(). Use let_value for upstream values.");
    }
    auto step = lower_vkexec_pass_step(std::move(expr.tag_), std::move(expr.data_), env);
    return append_lowered_step(std::move(chain), std::move(step));
  }
}

template<static_pass_step... Steps> struct materialize_pass_sequence_fn
{
  context_handle state_;
  std::tuple<Steps...> steps_;
  queue_affinity queue_;

  template<class... Values> [[nodiscard]] auto operator()(Values &&.../*values*/) -> pass_sequence_sender<Steps...>
  {
    return {
      .state_ = std::move(state_), .steps_ = std::move(steps_), .presentation_ = std::nullopt, .queue_ = queue_
    };
  }
};

template<vkexec_predecessor Pred, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<Pred, Steps...> &&chain) -> decltype(exec::write_attrs(
  stdexec::let_value(std::declval<Pred>(), std::declval<materialize_pass_sequence_fn<Steps...>>()),
  scheduler_env{}))
{
  scheduler const sched = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(chain.pred_));
  auto attrs = scheduler_env{ .state_ = scheduler_access::state(sched), .queue_ = chain.queue_ };
  auto work = stdexec::let_value(std::move(chain.pred_),
    materialize_pass_sequence_fn<Steps...>{
      .state_ = attrs.state_, .steps_ = std::move(chain.steps_), .queue_ = attrs.queue_ });
  // The final batch may select a different queue than the predecessor.
  return exec::write_attrs(std::move(work), std::move(attrs));
}

template<static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<schedule_sender, Steps...> &&chain)
  -> pass_sequence_sender<Steps...>
{
  return { .state_ = std::move(chain.pred_.state_),
    .steps_ = std::move(chain.steps_),
    .presentation_ = std::nullopt,
    .queue_ = chain.queue_ };
}

template<static_pass_step... Old, static_pass_step... Steps>
// NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
[[nodiscard]] auto materialize_pass_chain(pass_chain<pass_sequence_sender<Old...>, Steps...> &&chain)
  -> pass_sequence_sender<Old..., Steps...>
{
  auto state = std::move(chain.pred_.state_);
  return { .state_ = std::move(state),
    .steps_ = std::tuple_cat(std::move(chain.pred_.steps_), std::move(chain.steps_)),
    .presentation_ = std::move(chain.pred_.presentation_),
    .queue_ = chain.queue_ };
}

template<class Step, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(raw_pass_step_t /*tag*/, raw_pass_step_data<Step> data, Env const & /*env*/)
  -> Step
{ return std::move(data.step_); }

template<class Record, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(custom_pass_t /*tag*/, custom_pass_data<Record> data, Env const & /*env*/)
  -> custom_pass_step<Record>
{ return { .record_fn_ = std::move(data.record_fn_) }; }

template<class Record, class Env>
[[nodiscard]] auto lower_vkexec_pass_step(native_record_t /*tag*/, custom_pass_data<Record> data, Env const & /*env*/)
  -> native_record_step<Record>
{ return { { .record_fn_ = std::move(data.record_fn_) } }; }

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
