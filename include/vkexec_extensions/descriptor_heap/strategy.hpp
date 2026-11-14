#ifndef VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_STRATEGY_HPP
#define VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_STRATEGY_HPP

#include <vkexec/bind_resources.hpp>
#include <vkexec/detail/attributes.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec_extensions/descriptor_heap/resource_table.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace vkexec {

namespace detail {
  struct descriptor_heap_bind_resources_step_state;

  struct descriptor_heap_dynamic_bind_resources_data
  {
    handles::compute_pipeline const *pipe_{ nullptr };
    resource_table table_;
    heap_table_lower_env env_;
    std::vector<std::byte> push_;
  };

  template<push_constant_type Push> struct descriptor_heap_bind_resources_data
  {
    handles::compute_pipeline const *pipe_{ nullptr };
    resource_table table_;
    heap_table_lower_env env_;
    VKEXEC_NO_UNIQUE_ADDRESS Push push_{};
  };

  [[nodiscard]] auto record_descriptor_heap_bind_resources_step(context &ctx,
    VkCommandBuffer cmd,
    handles::compute_pipeline const *pipe,
    resource_table const &table,
    heap_table_lower_env env,
    std::span<std::byte const> push,
    std::shared_ptr<descriptor_heap_bind_resources_step_state> &state) -> status;

  auto release_descriptor_heap_bind_resources_step(
    std::shared_ptr<descriptor_heap_bind_resources_step_state> const &state) -> void;
}// namespace detail

struct descriptor_heap_t
{
};

inline constexpr descriptor_heap_t descriptor_heap{};

//! Descriptor-heap resource binding step for a pass sequence.
struct descriptor_heap_runtime_bind_resources_step
{
  handles::compute_pipeline const *pipe_{ nullptr };
  resource_table table_;
  heap_table_lower_env env_;
  std::vector<std::byte> push_;
  std::shared_ptr<detail::descriptor_heap_bind_resources_step_state> state_;

  auto record(context &ctx, VkCommandBuffer cmd, detail::pass_cleanup &cleanup) -> status;
  auto after_gpu() const -> void;
};

template<detail::push_constant_type Push> struct descriptor_heap_bind_resources_step
{
  handles::compute_pipeline const *pipe_{ nullptr };
  resource_table table_;
  heap_table_lower_env env_;
  VKEXEC_NO_UNIQUE_ADDRESS Push push_{};
  std::shared_ptr<detail::descriptor_heap_bind_resources_step_state> state_;

  auto record(context &ctx, VkCommandBuffer cmd, detail::pass_cleanup & /*cleanup*/) -> status
  {
    return detail::record_descriptor_heap_bind_resources_step(
      ctx, cmd, pipe_, table_, env_, detail::push_bytes(push_), state_);
  }

  auto after_gpu() const -> void { detail::release_descriptor_heap_bind_resources_step(state_); }
};

[[nodiscard]] auto make_descriptor_heap_bind_resources_step(descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte const> push) -> descriptor_heap_runtime_bind_resources_step;

template<std::size_t extent>
[[nodiscard]] auto bind_resources_custom(bind_resources_t const & /*cpo*/,
  descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte const, extent> push)
  -> detail::expr_closure<bind_resources_t, detail::descriptor_heap_dynamic_bind_resources_data>
{
  return detail::make_expr_closure(bind_resources_t{},
    detail::descriptor_heap_dynamic_bind_resources_data{
      .pipe_ = &pipe, .table_ = table, .env_ = env, .push_ = { push.begin(), push.end() } });
}

template<std::size_t extent>
[[nodiscard]] auto bind_resources_custom(bind_resources_t const & /*cpo*/,
  descriptor_heap_t strategy,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte, extent> push)
  -> detail::expr_closure<bind_resources_t, detail::descriptor_heap_dynamic_bind_resources_data>
{
  return bind_resources_custom(bind_resources_t{}, strategy, pipe, table, env, std::span<std::byte const>{ push });
}

[[nodiscard]] inline auto bind_resources_custom(bind_resources_t const & /*cpo*/,
  descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte const> push)
  -> detail::expr_closure<bind_resources_t, detail::descriptor_heap_dynamic_bind_resources_data>
{
  return detail::make_expr_closure(bind_resources_t{},
    detail::descriptor_heap_dynamic_bind_resources_data{
      .pipe_ = &pipe, .table_ = table, .env_ = env, .push_ = { push.begin(), push.end() } });
}

[[nodiscard]] inline auto bind_resources_custom(bind_resources_t const & /*cpo*/,
  descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env)
  -> detail::expr_closure<bind_resources_t, detail::descriptor_heap_bind_resources_data<detail::no_push_constants>>
{
  return detail::make_expr_closure(bind_resources_t{},
    detail::descriptor_heap_bind_resources_data<detail::no_push_constants>{
      .pipe_ = &pipe, .table_ = table, .env_ = env, .push_ = {} });
}

template<class Params>
  requires std::is_trivially_copyable_v<Params> && (!detail::is_byte_span_v<Params>)
[[nodiscard]] auto bind_resources_custom(bind_resources_t const & /*cpo*/,
  descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  Params const &params) -> detail::expr_closure<bind_resources_t, detail::descriptor_heap_bind_resources_data<Params>>
{
  return detail::make_expr_closure(bind_resources_t{},
    detail::descriptor_heap_bind_resources_data<Params>{
      .pipe_ = &pipe, .table_ = table, .env_ = env, .push_ = params });
}

namespace detail {

  template<class Env>
  [[nodiscard]] auto lower_vkexec_pass_step(bind_resources_t /*tag*/,
    descriptor_heap_dynamic_bind_resources_data data,
    Env const & /*env*/) -> descriptor_heap_runtime_bind_resources_step
  {
    return { .pipe_ = data.pipe_,
      .table_ = std::move(data.table_),
      .env_ = data.env_,
      .push_ = std::move(data.push_),
      .state_ = {} };
  }

  template<push_constant_type Push, class Env>
  [[nodiscard]] auto lower_vkexec_pass_step(bind_resources_t /*tag*/,
    descriptor_heap_bind_resources_data<Push> data,
    Env const & /*env*/) -> descriptor_heap_bind_resources_step<Push>
  {
    return { .pipe_ = data.pipe_,
      .table_ = std::move(data.table_),
      .env_ = data.env_,
      .push_ = std::move(data.push_),
      .state_ = {} };
  }

}// namespace detail

}// namespace vkexec

#endif// VKEXEC_EXTENSIONS_DESCRIPTOR_HEAP_STRATEGY_HPP
