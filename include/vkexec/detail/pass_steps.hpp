#ifndef VKEXEC_DETAIL_PASS_STEPS_HPP
#define VKEXEC_DETAIL_PASS_STEPS_HPP

#include <vkexec/detail/sender_expr.hpp>
#include <vkexec/detail/submission_id.hpp>
#include <vkexec/submit_scope.hpp>

#include <functional>
#include <tuple>

namespace vkexec::detail {

//! An unset affinity uses the context compute queue.
using queue_affinity = std::optional<queue_ref>;

//! Queue and identity of the submission currently recording a pass.
//! `submission_id` identifies a submission attempt, including attempts that
//! fail before queue submission. IDs are process-local and are not persistent.
//! IDs are allocated lazily. A step that needs an identity must call
//! `ensure_submission_id()` before copying this structure for `after_gpu()`;
//! otherwise its copy retains the zero, unassigned ID. The reference passed
//! to `record()` is valid only for that call.
struct pass_recording_info
{
  queue_ref queue_{};
  mutable std::uint64_t submission_id_{};
  mutable std::uint32_t next_region_index_{};

  [[nodiscard]] auto ensure_submission_id() const noexcept -> std::uint64_t
  {
    if (submission_id_ == 0) { submission_id_ = detail::allocate_submission_id(); }
    return submission_id_;
  }

  [[nodiscard]] auto allocate_region_index() const noexcept -> std::uint32_t { return next_region_index_++; }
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

struct native_record_t
{
};

template<class Record> struct native_record_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(context & /*ctx*/, VkCommandBuffer cmd) -> status
  {
    std::invoke(record_fn_, cmd);
    return {};
  }
};

template<class Step>
  concept static_pass_step = std::move_constructible<Step>
                             && (requires(Step &step, context &ctx, VkCommandBuffer cmd) {
                                  { step.record(ctx, cmd) } -> std::same_as<status>;
                                }
                               || requires(Step &step,
                                 context &ctx,
                                 VkCommandBuffer cmd,
                                 pass_recording_info const &info) {
                                    { step.record(ctx, cmd, info) } -> std::same_as<status>;
                                  });

template<static_pass_step Step>
[[nodiscard]] auto record_step(Step &step, context &ctx, VkCommandBuffer cmd, pass_recording_info const &info) -> status
{
  if constexpr (requires {
                  { step.record(ctx, cmd, info) } -> std::same_as<status>;
                }) {
    return step.record(ctx, cmd, info);
  } else {
    return step.record(ctx, cmd);
  }
}

inline constexpr std::uint64_t first_submission_id = 1;
[[nodiscard]] inline auto recording_info(queue_ref queue) noexcept -> pass_recording_info
{ return pass_recording_info{ .queue_ = queue }; }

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

template<class... Steps>
[[nodiscard]] auto
  record_static_steps(context &ctx, VkCommandBuffer cmd, std::tuple<Steps...> &steps, pass_recording_info const &info)
    -> status
{
  status result{};
  auto record_one = [&ctx, cmd, &info, &result](auto &step) -> bool {
    auto current = record_step(step, ctx, cmd, info);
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
  if (auto recorded = record_static_steps(facade, scope.cmd_, steps, recording_info(scope.queue_)); !recorded) {
    return fail(recorded);
  }
  return scope.end_recording();
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_STEPS_HPP
