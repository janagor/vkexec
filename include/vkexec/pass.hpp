#ifndef VKEXEC_PASS_HPP
#define VKEXEC_PASS_HPP

//! \file
//! Compute pass recording, pass sequences, and stdexec pipe adaptors.

#include <vkexec/detail/pass_sequence_submit.hpp>

#include <algorithm>
#include <initializer_list>

namespace vkexec {

/**
 * Sender that records a list of pass steps and submits them for GPU execution.
 *
 * `start()` records and submits the sequence, then returns without waiting for GPU
 * completion on the successful path. After the submission fence signals,
 * completion is transferred to the context host scheduler, where `after_gpu`
 * callbacks run and the receiver is completed.
 *
 * Built by piping `schedule()` into `compute_pass(...)` and optional barriers.
 *
 * ~~~~~~~~~~~{.cpp}
 * auto graph = stdexec::schedule(ctx->get_scheduler())
 *   | vkexec::compute_pass(bound, params, work_count)
 *   | vkexec::barrier::compute_to_compute()
 *   | vkexec::compute_pass(bound, params, work_count);
 * vkexec::sync_wait(std::move(graph));
 * ~~~~~~~~~~~
 *
 * @see compute_pass
 */
template<detail::static_pass_step... Steps> struct pass_sequence_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = pass_completion_signatures;

  detail::context_handle state_;
  std::tuple<Steps...> steps_;
  std::optional<sequence_presentation> presentation_;
  queue_affinity queue_;

  using step_storage_t = std::tuple<Steps...>;

  [[nodiscard]] auto get_env() const noexcept -> scheduler_env { return scheduler_env{ .state_ = state_ }; }

  template<class Receiver> using op_state = detail::pass_sequence_op_state<step_storage_t, Receiver>;

  template<class Receiver>
    requires(std::copy_constructible<Steps> && ...)
  [[nodiscard]] auto connect(Receiver receiver) const & noexcept(
    std::is_nothrow_copy_constructible_v<step_storage_t>
    && std::is_nothrow_copy_constructible_v<decltype(presentation_)> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = state_,
      .steps_ = steps_,
      .queue_ = queue_,
      .presentation_ = presentation_,
      .receiver_ = std::move(receiver),
      .submit_op_ = std::nullopt,
    };
  }

  template<class Receiver>
  [[nodiscard]] auto connect(Receiver receiver) && noexcept(
    std::is_nothrow_move_constructible_v<step_storage_t> && std::is_nothrow_move_constructible_v<Receiver>)
    -> op_state<Receiver>
  {
    return op_state<Receiver>{
      .state_ = std::move(state_),
      .steps_ = std::move(steps_),
      .queue_ = queue_,
      .presentation_ = std::move(presentation_),
      .receiver_ = std::move(receiver),
      .submit_op_ = std::nullopt,
    };
  }
};

}// namespace vkexec

namespace vkexec {

/**
 * Builds a direct-dispatch compute pass with push constants `params`.
 *
 * @param bind Pipeline / layout / set.
 * @param params Trivially copyable push-constant blob.
 * @param groups Workgroup counts.
 */
struct compute_pass_t
{
  template<detail::push_constant_type Params>
  [[nodiscard]] auto operator()(compute_bind bind, Params const &params, dispatch groups) const
    -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<Params, dispatch>>;

  template<detail::push_constant_type Params>
  [[nodiscard]] auto operator()(compute_bind bind, Params const &params, indirect_dispatch groups) const
    -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<Params, indirect_dispatch>>;

  [[nodiscard]] auto operator()(compute_bind bind, dispatch groups) const
    -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<detail::no_push_constants, dispatch>>;
  [[nodiscard]] auto operator()(compute_bind bind, indirect_dispatch groups) const
    -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<detail::no_push_constants, indirect_dispatch>>;

  template<detail::push_constant_type Params>
  [[nodiscard]] auto
    operator()(handles::compute_pipeline const &pipe, VkDescriptorSet set, Params const &params, dispatch groups) const;

  template<detail::push_constant_type Params>
  [[nodiscard]] auto operator()(handles::compute_pipeline const &pipe,
    VkDescriptorSet set,
    Params const &params,
    std::uint32_t work_count) const;

  [[nodiscard]] auto
    operator()(handles::compute_pipeline const &pipe, VkDescriptorSet set, std::uint32_t work_count) const;

  template<detail::push_constant_type Params>
  [[nodiscard]] auto operator()(handles::compute_pipeline const &pipe,
    VkDescriptorSet set,
    resource_table const &resources,
    Params const &params,
    std::uint32_t work_count) const -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<Params, dispatch>>
  {
    return (*this)(bind_compute(pipe, set, resources), params, groups_for(pipe, work_count));
  }

  [[nodiscard]] auto operator()(handles::compute_pipeline const &pipe,
    VkDescriptorSet set,
    resource_table const &resources,
    std::uint32_t work_count) const
    -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<detail::no_push_constants, dispatch>>
  {
    return (*this)(bind_compute(pipe, set, resources), groups_for(pipe, work_count));
  }

  template<class Bound, detail::push_constant_type Params>
    requires requires(Bound const &bound, std::uint32_t count) {
      { bound.bind() } -> std::same_as<compute_bind>;
      { bound.pipe_->groups_for(count) } -> std::same_as<dispatch>;
    }
  [[nodiscard]] auto operator()(Bound const &bound, Params const &params, std::uint32_t work_count) const
  {
    return (*this)(bound.bind(), params, bound.pipe_->groups_for(work_count));
  }

  template<class Bound>
    requires requires(Bound const &bound, std::uint32_t count) {
      { bound.bind() } -> std::same_as<compute_bind>;
      { bound.pipe_->groups_for(count) } -> std::same_as<dispatch>;
    }
  [[nodiscard]] auto operator()(Bound const &bound, std::uint32_t work_count) const
  {
    return (*this)(bound.bind(), bound.pipe_->groups_for(work_count));
  }

  template<class Pipe, detail::push_constant_type Params>
    requires requires(Pipe const &pipe, VkDescriptorSet set, std::uint32_t count) {
      pipe.bind(set);
      pipe.groups_for(count);
    }
  [[nodiscard]] auto
    operator()(Pipe const &pipe, VkDescriptorSet set, Params const &params, std::uint32_t work_count) const
  {
    return (*this)(pipe.bind(set), params, pipe.groups_for(work_count));
  }

  template<class Pipe, detail::push_constant_type Params>
    requires requires(Pipe const &pipe, VkDescriptorSet set, resource_table const &resources, std::uint32_t count) {
      pipe.bind(set, resources);
      pipe.groups_for(count);
    }
  [[nodiscard]] auto operator()(Pipe const &pipe,
    VkDescriptorSet set,
    resource_table const &resources,
    Params const &params,
    std::uint32_t work_count) const -> decltype((*this)(pipe.bind(set, resources), params, pipe.groups_for(work_count)))
  {
    return (*this)(pipe.bind(set, resources), params, pipe.groups_for(work_count));
  }

  template<class Pipe>
    requires requires(Pipe const &pipe, VkDescriptorSet set, resource_table const &resources, std::uint32_t count) {
      pipe.bind(set, resources);
      pipe.groups_for(count);
    }
  [[nodiscard]] auto
    operator()(Pipe const &pipe, VkDescriptorSet set, resource_table const &resources, std::uint32_t work_count) const
    -> decltype((*this)(pipe.bind(set, resources), pipe.groups_for(work_count)))
  {
    return (*this)(pipe.bind(set, resources), pipe.groups_for(work_count));
  }

  template<class Pipe>
    requires requires(Pipe const &pipe, VkDescriptorSet set, std::uint32_t count) {
      pipe.bind(set);
      pipe.groups_for(count);
    }
  [[nodiscard]] auto operator()(Pipe const &pipe, VkDescriptorSet set, std::uint32_t work_count) const
  {
    return (*this)(pipe.bind(set), pipe.groups_for(work_count));
  }

  template<class... Args>
    requires requires(compute_pass_t const &self, Args &&...args) {
      compute_pass_custom(self, std::forward<Args>(args)...);
    }
  [[nodiscard]] auto operator()(Args &&...args) const
    -> decltype(compute_pass_custom(*this, std::forward<Args>(args)...))
  {
    return compute_pass_custom(*this, std::forward<Args>(args)...);
  }

  template<vkexec_predecessor Sender, class... Args>
    requires requires(compute_pass_t const &self, Sender &&sender, Args &&...args) {
      std::forward<Sender>(sender) | self(std::forward<Args>(args)...);
    }
  [[nodiscard]] auto operator()(Sender &&sender, Args &&...args) const
    noexcept(noexcept(std::forward<Sender>(sender) | (*this)(std::forward<Args>(args)...)))
      -> decltype(std::forward<Sender>(sender) | (*this)(std::forward<Args>(args)...))
  {
    return std::forward<Sender>(sender) | (*this)(std::forward<Args>(args)...);
  }
};

inline constexpr compute_pass_t compute_pass{};

//! Returns the specialized local workgroup size as a `dispatch`.
[[nodiscard]] inline auto local_size(handles::compute_pipeline const &pipe) noexcept -> dispatch
{
  return dispatch{
    .x_ = std::get<0>(pipe.local_size_), .y_ = std::get<1>(pipe.local_size_), .z_ = std::get<2>(pipe.local_size_)
  };
}

//! Returns workgroup counts covering `work_count` invocations along X.
[[nodiscard]] inline auto groups_for(handles::compute_pipeline const &pipe, std::uint32_t work_count) noexcept
  -> dispatch
{
  return dispatch_groups_for(work_count, std::get<0>(pipe.local_size_));
}

//! Convenience overload that binds `pipe` with `set` before building the closure.
namespace detail {

  template<class T> struct is_pass_sequence_sender : std::false_type
  {
  };

  template<class... Steps> struct is_pass_sequence_sender<pass_sequence_sender<Steps...>> : std::true_type
  {
  };

  template<class T>
  inline constexpr bool is_pass_sequence_sender_v = is_pass_sequence_sender<std::remove_cvref_t<T>>::value;

  struct raw_pass_step_t
  {
  };


  template<static_pass_step Step> struct raw_pass_step_data
  {
    VKEXEC_NO_UNIQUE_ADDRESS Step step_;
  };

}// namespace detail

//! Selects the queue before the first pass. Mid-sequence selection is a compile-time error.
[[nodiscard]] inline auto on_queue(queue_ref queue) -> detail::expr_closure<detail::on_queue_t, queue_ref>
{
  return detail::make_expr_closure(detail::on_queue_t{}, queue);
}

//! Record raw Vulkan commands in sequence order. The caller supplies all barriers
//! and layout transitions. The callback returns void or status.
template<class Record>
  requires std::move_constructible<std::decay_t<Record>> && std::invocable<std::decay_t<Record> &, VkCommandBuffer>
           && (std::same_as<std::invoke_result_t<std::decay_t<Record> &, VkCommandBuffer>, void>
               || std::same_as<std::invoke_result_t<std::decay_t<Record> &, VkCommandBuffer>, status>)
[[nodiscard]] auto custom_pass(Record &&record)
  -> detail::expr_closure<detail::custom_pass_t, detail::custom_pass_data<std::decay_t<Record>>>
{
  return detail::make_expr_closure(detail::custom_pass_t{},
    detail::custom_pass_data<std::decay_t<Record>>{ .record_fn_ = std::forward<Record>(record) });
}

template<detail::static_pass_step Step>
[[nodiscard]] auto make_pass_adaptor(Step step) noexcept(std::is_nothrow_move_constructible_v<Step>)
  -> detail::expr_closure<detail::raw_pass_step_t, detail::raw_pass_step_data<Step>>
{
  return detail::make_expr_closure(
    detail::raw_pass_step_t{}, detail::raw_pass_step_data<Step>{ .step_ = std::move(step) });
}


template<detail::push_constant_type Params>
// NOLINTNEXTLINE(performance-unnecessary-value-param)
auto compute_pass_t::operator()(compute_bind bind, Params const &params, dispatch groups) const
  -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<Params, dispatch>>
{
  return detail::make_expr_closure(*this,
    detail::compute_pass_data<Params, dispatch>{ .bind_ = std::move(bind), .push_ = params, .dispatch_info_ = groups });
}

template<detail::push_constant_type Params>
// NOLINTNEXTLINE(performance-unnecessary-value-param)
auto compute_pass_t::operator()(compute_bind bind, Params const &params, indirect_dispatch groups) const
  -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<Params, indirect_dispatch>>
{
  return detail::make_expr_closure(*this,
    detail::compute_pass_data<Params, indirect_dispatch>{
      .bind_ = std::move(bind), .push_ = params, .dispatch_info_ = groups });
}

inline auto compute_pass_t::operator()(compute_bind bind, dispatch groups) const
  -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<detail::no_push_constants, dispatch>>
{
  return detail::make_expr_closure(*this,
    detail::compute_pass_data<detail::no_push_constants, dispatch>{
      .bind_ = std::move(bind), .push_ = {}, .dispatch_info_ = groups });
}

inline auto compute_pass_t::operator()(compute_bind bind, indirect_dispatch groups) const
  -> detail::expr_closure<compute_pass_t, detail::compute_pass_data<detail::no_push_constants, indirect_dispatch>>
{
  return detail::make_expr_closure(*this,
    detail::compute_pass_data<detail::no_push_constants, indirect_dispatch>{
      .bind_ = std::move(bind), .push_ = {}, .dispatch_info_ = groups });
}

template<detail::push_constant_type Params>
auto compute_pass_t::operator()(handles::compute_pipeline const &pipe,
  VkDescriptorSet set,
  Params const &params,
  dispatch groups) const
{
  return (*this)(bind_compute(pipe, set), params, groups);
}

template<detail::push_constant_type Params>
auto compute_pass_t::operator()(handles::compute_pipeline const &pipe,
  VkDescriptorSet set,
  Params const &params,
  std::uint32_t work_count) const
{
  return (*this)(pipe, set, params, groups_for(pipe, work_count));
}

inline auto
  compute_pass_t::operator()(handles::compute_pipeline const &pipe, VkDescriptorSet set, std::uint32_t work_count) const
{
  return (*this)(bind_compute(pipe, set), groups_for(pipe, work_count));
}

}// namespace vkexec

#include <vkexec/detail/pass_lowering.hpp>

#endif// VKEXEC_PASS_HPP
