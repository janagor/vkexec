#ifndef VKEXEC_DETAIL_PASS_STEPS_HPP
#define VKEXEC_DETAIL_PASS_STEPS_HPP

#include <vkexec/detail/pass_types.hpp>

namespace vkexec::detail {

struct no_push_constants
{
};

struct on_queue_t
{
  template<vkexec_predecessor Child>
  [[nodiscard]] static auto get_env(queue_ref queue, Child const &child) noexcept -> scheduler_env
  {
    auto const sched = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(child));
    return { .state_ = scheduler_access::state(sched), .queue_ = queue };
  }
};

struct custom_pass_t
{
};

struct native_record_t
{
};

template<class Record> struct custom_pass_data
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;
};

template<class Record> struct custom_pass_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(context & /*ctx*/, VkCommandBuffer cmd, pass_cleanup & /*cleanup*/) -> status
  {
    if constexpr (std::same_as<decltype(std::invoke(record_fn_, cmd)), status>) {
      return std::invoke(record_fn_, cmd);
    } else {
      std::invoke(record_fn_, cmd);
      return {};
    }
  }
};

template<class Record> struct native_record_step : custom_pass_step<Record>
{
};

template<class Step> inline constexpr bool is_native_record_step = false;
template<class Record> inline constexpr bool is_native_record_step<native_record_step<Record>> = true;

template<class T> struct is_byte_span : std::false_type
{
};

template<std::size_t extent> struct is_byte_span<std::span<std::byte, extent>> : std::true_type
{
};

template<std::size_t extent> struct is_byte_span<std::span<std::byte const, extent>> : std::true_type
{
};

template<class T>

inline constexpr bool is_byte_span_v = is_byte_span<std::remove_cvref_t<T>>::value;

template<class T>
concept dispatch_kind =
  std::same_as<std::remove_cvref_t<T>, dispatch> || std::same_as<std::remove_cvref_t<T>, indirect_dispatch>;

template<class T>
concept push_constant_type = std::same_as<std::remove_cvref_t<T>, no_push_constants>
                             || (std::is_trivially_copyable_v<std::remove_cvref_t<T>> && !is_byte_span_v<T>);

template<class Step>
  concept static_pass_step = std::move_constructible<Step>
                             && (requires(Step &step, context &ctx, VkCommandBuffer cmd, pass_cleanup &cleanup) {
                                  { step.record(ctx, cmd, cleanup) } -> std::same_as<status>;
                                }
                               || requires(Step &step,
                                 context &ctx,
                                 VkCommandBuffer cmd,
                                 pass_cleanup &cleanup,
                                 pass_recording_info const &info) {
                                    { step.record(ctx, cmd, cleanup, info) } -> std::same_as<status>;
                                  });

template<static_pass_step Step>
[[nodiscard]] auto
  record_step(Step &step, context &ctx, VkCommandBuffer cmd, pass_cleanup &cleanup, pass_recording_info const &info)
    -> status
{
  if constexpr (requires {
                  { step.record(ctx, cmd, cleanup, info) } -> std::same_as<status>;
                }) {
    return step.record(ctx, cmd, cleanup, info);
  } else {
    return step.record(ctx, cmd, cleanup);
  }
}

inline constexpr std::uint64_t first_submission_id = 1;
[[nodiscard]] inline auto recording_info(queue_ref queue) noexcept -> pass_recording_info
{ return pass_recording_info{ .queue_ = queue }; }

template<class T>
concept sender_adaptor_closure =
  std::derived_from<std::decay_t<T>, stdexec::sender_adaptor_closure<std::decay_t<T>>>
  && std::move_constructible<std::decay_t<T>> && std::constructible_from<std::decay_t<T>, T>;

template<class Step> auto run_after_gpu(Step &step) -> status
{
  if constexpr (requires {
                  { step.after_gpu() } -> std::same_as<status>;
                }) {
    return step.after_gpu();
  } else if constexpr (requires {
                         { step.after_gpu() } -> std::same_as<void>;
                       }) {
    step.after_gpu();
  }
  return {};
}

template<class Step> auto commit_after_gpu(Step &step) -> void
{
  if constexpr (requires {
                  { step.commit_after_gpu() } -> std::same_as<void>;
                }) {
    step.commit_after_gpu();
  }
}

[[nodiscard]] inline auto push_bytes(no_push_constants const & /*unused*/) noexcept -> std::span<std::byte const>
{ return {}; }

template<class Push>
  requires std::is_trivially_copyable_v<Push>
[[nodiscard]] auto push_bytes(Push const &push) noexcept -> std::span<std::byte const>
{ return std::as_bytes(std::span{ &push, std::size_t{ 1 } }); }

template<push_constant_type Push, dispatch_kind Dispatch> struct compute_pass_step
{
  compute_bind bind_{};
  VKEXEC_NO_UNIQUE_ADDRESS Push push_{};
  Dispatch dispatch_info_{};

  auto record(context & /*ctx*/, VkCommandBuffer cmd, pass_cleanup & /*cleanup*/) -> status
  {
    auto const bytes = push_bytes(push_);
    void const *const data = bytes.empty() ? nullptr : static_cast<void const *>(bytes.data());
    record_pass(cmd, bind_, data, static_cast<std::uint32_t>(bytes.size()), dispatch_info_);
    return {};
  }
};

template<push_constant_type Push, dispatch_kind Dispatch> struct compute_pass_data
{
  compute_bind bind_{};
  VKEXEC_NO_UNIQUE_ADDRESS Push push_{};
  Dispatch dispatch_info_{};
};

template<class Tag> struct barrier_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Tag tag_;

  auto record(context &ctx, VkCommandBuffer cmd, pass_cleanup & /*cleanup*/) -> status { return tag_(ctx, cmd); }
};

template<class Tag> [[nodiscard]] auto make_barrier_step(Tag tag) -> barrier_step<Tag>
{ return barrier_step<Tag>{ .tag_ = std::move(tag) }; }

template<class Record> struct callback_pass_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(context &ctx, VkCommandBuffer cmd, pass_cleanup &cleanup) -> status
  { return record_fn_(ctx, cmd, cleanup); }
};

template<class Record, class AfterGpu> struct callback_after_gpu_pass_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;
  VKEXEC_NO_UNIQUE_ADDRESS AfterGpu after_gpu_fn_;

  auto record(context &ctx, VkCommandBuffer cmd, pass_cleanup &cleanup) -> status
  { return record_fn_(ctx, cmd, cleanup); }

  auto after_gpu() -> decltype(auto) { return after_gpu_fn_(); }
};

template<class Record> [[nodiscard]] auto make_callback_pass_step(Record record)
{ return callback_pass_step<Record>{ .record_fn_ = std::move(record) }; }

template<class Record, class AfterGpu> [[nodiscard]] auto make_callback_pass_step(Record record, AfterGpu after_gpu)
{
  return callback_after_gpu_pass_step<Record, AfterGpu>{ .record_fn_ = std::move(record),
    .after_gpu_fn_ = std::move(after_gpu) };
}

template<class... Steps>
[[nodiscard]] auto record_static_steps(context &ctx,
  VkCommandBuffer cmd,
  pass_cleanup &cleanup,
  std::tuple<Steps...> &steps,
  pass_recording_info const &info) -> status
{
  status result{};
  auto record_one = [&ctx, cmd, &cleanup, &info, &result](auto &step) -> bool {
    auto current = record_step(step, ctx, cmd, cleanup, info);
    if (!current) {
      result = fail(current);
      return false;
    }
    return true;
  };
  bool const success = std::apply([&record_one](auto &...step) -> bool { return (record_one(step) && ...); }, steps);
  if (!success) { return result; }
  return {};
}

template<class... Steps>
[[nodiscard]] auto record_pass_steps(submit_scope &scope, std::tuple<Steps...> &steps) -> status
{
  auto facade = context_access::facade(scope.state_);
  if (auto recorded = record_static_steps(facade, scope.cmd_, scope.cleanup_, steps, recording_info(scope.queue_));
    !recorded) {
    return fail(recorded);
  }
  return scope.end_recording();
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_STEPS_HPP
