#ifndef VKEXEC_DETAIL_PASS_STEPS_HPP
#define VKEXEC_DETAIL_PASS_STEPS_HPP

#include <vkexec/detail/attributes.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/submission_options.hpp>

#include <functional>
#include <tuple>
#include <vector>

namespace vkexec::detail {

template<class Record> struct native_record_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(VkCommandBuffer cmd) -> void { std::invoke(record_fn_, cmd); }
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
concept static_pass_step = std::move_constructible<Step> && requires(Step &step, VkCommandBuffer cmd) {
  { step.record(cmd) } -> std::same_as<void>;
};

template<class... Steps> auto record_static_steps(VkCommandBuffer cmd, std::tuple<Steps...> &steps) -> void
{
  std::apply([cmd](auto &...step) -> void { (step.record(cmd), ...); }, steps);
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_PASS_STEPS_HPP
