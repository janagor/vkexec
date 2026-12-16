#ifndef VKEXEC_DETAIL_PASS_STEPS_HPP
#define VKEXEC_DETAIL_PASS_STEPS_HPP

#include <vkexec/detail/attributes.hpp>
#include <vkexec/detail/submission_id.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/submission_options.hpp>

#include <functional>
#include <tuple>
#include <vector>

namespace vkexec::detail {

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

template<class Record> struct native_record_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(queue_context & /*ctx*/, VkCommandBuffer cmd) -> status
  {
    std::invoke(record_fn_, cmd);
    return {};
  }
};

struct owned_submission_sync
{
  explicit owned_submission_sync(submission_options options)
    : waits_(lower(options.waits)), signals_(lower(options.signals))
  {}

  [[nodiscard]] auto view() const noexcept -> submission_sync { return { .waits_ = waits_, .signals_ = signals_ }; }

private:
  [[nodiscard]] static auto lower(std::span<semaphore_op const> entries) -> std::vector<VkSemaphoreSubmitInfo>
  {
    std::vector<VkSemaphoreSubmitInfo> result;
    result.reserve(entries.size());
    for (auto const &entry : entries) {
      result.push_back({ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .semaphore = entry.semaphore,
        .value = entry.value,
        .stageMask = entry.stage_mask,
        .deviceIndex = 0 });
    }
    return result;
  }

  std::vector<VkSemaphoreSubmitInfo> waits_;
  std::vector<VkSemaphoreSubmitInfo> signals_;
};

template<class Step> struct configured_record_step : Step
{
  owned_submission_sync sync_;
};

template<class Step> inline constexpr bool configures_submission = false;
template<class Step> inline constexpr bool configures_submission<configured_record_step<Step>> = true;

template<class First, class... Rest>
[[nodiscard]] auto batch_sync(std::tuple<First, Rest...> const &steps) noexcept -> submission_sync
{
  static_assert((!configures_submission<Rest> && ...), "A configured vkexec::record must start a submission batch");
  if constexpr (configures_submission<First>) { return std::get<0>(steps).sync_.view(); }
  return {};
}

template<class Step>
  concept static_pass_step = std::move_constructible<Step>
                             && (requires(Step &step, queue_context &ctx, VkCommandBuffer cmd) {
                                  { step.record(ctx, cmd) } -> std::same_as<status>;
                                }
                               || requires(Step &step,
                                 queue_context &ctx,
                                 VkCommandBuffer cmd,
                                 pass_recording_info const &info) {
                                    { step.record(ctx, cmd, info) } -> std::same_as<status>;
                                  });

template<static_pass_step Step>
[[nodiscard]] auto record_step(Step &step, queue_context &ctx, VkCommandBuffer cmd, pass_recording_info const &info)
  -> status
{
  if constexpr (requires {
                  { step.record(ctx, cmd, info) } -> std::same_as<status>;
                }) {
    return step.record(ctx, cmd, info);
  } else {
    return step.record(ctx, cmd);
  }
}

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
[[nodiscard]] auto record_static_steps(queue_context &ctx,
  VkCommandBuffer cmd,
  std::tuple<Steps...> &steps,
  pass_recording_info const &info) -> status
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

template<class... Steps> auto run_after_gpu(std::tuple<Steps...> &steps) -> status
{
  status outcome{};
  std::apply(
    [&outcome](
      auto &...step) -> void { ((outcome ? static_cast<void>(outcome = detail::run_after_gpu(step)) : void()), ...); },
    steps);
  return outcome;
}

template<class... Steps> auto commit_after_gpu(std::tuple<Steps...> &steps) -> void
{
  std::apply([](auto &...step) -> void { (detail::commit_after_gpu(step), ...); }, steps);
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_STEPS_HPP
