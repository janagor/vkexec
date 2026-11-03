#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/submission.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/device_procs.hpp>

#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>

#include "detail/test_vulkan_dispatch.hpp"

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace vkexec::detail {

auto legacy_wait_stage(VkPipelineStageFlags2 stage) -> result<VkPipelineStageFlags>
{
  if (stage == VK_PIPELINE_STAGE_2_NONE) {
    return fail(errc::unsupported, "NONE wait stage cannot be represented by legacy submission");
  }
  if ((stage & VK_PIPELINE_STAGE_2_HOST_BIT) != 0) {
    return fail(errc::unsupported, "HOST wait stage cannot be represented by legacy submission");
  }
  return legacy_stage_mask(stage);
}

auto legacy_signal_stage(VkPipelineStageFlags2 stage) -> status
{
  if (stage != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
    return fail(errc::unsupported, "signal stage cannot be represented by legacy submission");
  }
  return {};
}

auto lower_legacy_submit(queue_submit const &info, bool legacy_timeline_submit_info_available)
  -> result<legacy_submission>
{
  legacy_submission lowered{};
  lowered.legacy_timeline_submit_info_available_ = legacy_timeline_submit_info_available;
  lowered.wait_semaphores_.reserve(info.waits_.size());
  lowered.wait_stages_.reserve(info.waits_.size());
  lowered.wait_values_.reserve(info.waits_.size());
  lowered.signal_semaphores_.reserve(info.signals_.size());
  lowered.signal_values_.reserve(info.signals_.size());
  for (semaphore_submit const &entry : info.waits_) {
    VKEXEC_TRY_ASSIGN(stage, legacy_wait_stage(entry.stage_));
    lowered.wait_semaphores_.push_back(entry.semaphore_);
    lowered.wait_stages_.push_back(stage);
    lowered.wait_values_.push_back(entry.value_);
  }
  for (semaphore_submit const &entry : info.signals_) {
    VKEXEC_TRY(legacy_signal_stage(entry.stage_));
    lowered.signal_semaphores_.push_back(entry.semaphore_);
    lowered.signal_values_.push_back(entry.value_);
  }
  return lowered;
}

auto legacy_submission::make_submit_info(queue_submit const &info) const noexcept -> legacy_submission_view
{ return legacy_submission_view{ *this, info }; }

legacy_submission_view::legacy_submission_view(legacy_submission const &lowered, queue_submit const &info) noexcept
  : timeline_{ .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .pNext = nullptr,
      .waitSemaphoreValueCount = static_cast<std::uint32_t>(lowered.wait_values_.size()),
      .pWaitSemaphoreValues = lowered.wait_values_.empty() ? nullptr : lowered.wait_values_.data(),
      .signalSemaphoreValueCount = static_cast<std::uint32_t>(lowered.signal_values_.size()),
      .pSignalSemaphoreValues = lowered.signal_values_.empty() ? nullptr : lowered.signal_values_.data() },
    submit_{ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = lowered.legacy_timeline_submit_info_available_ ? &timeline_ : nullptr,
      .waitSemaphoreCount = static_cast<std::uint32_t>(lowered.wait_semaphores_.size()),
      .pWaitSemaphores = lowered.wait_semaphores_.empty() ? nullptr : lowered.wait_semaphores_.data(),
      .pWaitDstStageMask = lowered.wait_stages_.empty() ? nullptr : lowered.wait_stages_.data(),
      .commandBufferCount = static_cast<std::uint32_t>(info.command_buffers_.size()),
      .pCommandBuffers = info.command_buffers_.data(),
      .signalSemaphoreCount = static_cast<std::uint32_t>(lowered.signal_semaphores_.size()),
      .pSignalSemaphores = lowered.signal_semaphores_.empty() ? nullptr : lowered.signal_semaphores_.data() }
{}

auto lower_synchronization2_submit(queue_submit const &info) -> synchronization2_submission
{
  synchronization2_submission lowered{};
  lowered.commands_.reserve(info.command_buffers_.size());
  lowered.waits_.reserve(info.waits_.size());
  lowered.signals_.reserve(info.signals_.size());
  for (VkCommandBuffer cmd : info.command_buffers_) {
    lowered.commands_.push_back(VkCommandBufferSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .pNext = nullptr, .commandBuffer = cmd, .deviceMask = 1 });
  }
  for (semaphore_submit const &entry : info.waits_) {
    lowered.waits_.push_back(VkSemaphoreSubmitInfo{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .pNext = nullptr,
      .semaphore = entry.semaphore_,
      .value = entry.value_,
      .stageMask = entry.stage_,
      .deviceIndex = 0 });
  }
  for (semaphore_submit const &entry : info.signals_) {
    lowered.signals_.push_back(VkSemaphoreSubmitInfo{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .pNext = nullptr,
      .semaphore = entry.semaphore_,
      .value = entry.value_,
      .stageMask = entry.stage_,
      .deviceIndex = 0 });
  }
  return lowered;
}

auto synchronization2_submission::submit_info() const noexcept -> VkSubmitInfo2
{
  return VkSubmitInfo2{ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
    .pNext = nullptr,
    .flags = 0,
    .waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits_.size()),
    .pWaitSemaphoreInfos = waits_.empty() ? nullptr : waits_.data(),
    .commandBufferInfoCount = static_cast<std::uint32_t>(commands_.size()),
    .pCommandBufferInfos = commands_.empty() ? nullptr : commands_.data(),
    .signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals_.size()),
    .pSignalSemaphoreInfos = signals_.empty() ? nullptr : signals_.data() };
}

auto submit(queue_submit const &info,
  VkQueue queue,
  synchronization_backend backend,
  bool legacy_timeline_submit_info_available,
  device_procs const &procs,
  queue_synchronization_state &queue_state) -> status
{
  if (info.command_buffers_.empty()) {
    return fail(errc::invalid_argument, "queue_submit requires at least one command buffer");
  }
  if (queue == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "queue_submit requires a VkQueue"); }
  if (std::ranges::any_of(
        info.waits_, [](semaphore_submit const &wait) -> bool { return wait.semaphore_ == VK_NULL_HANDLE; })) {
    return fail(errc::invalid_argument, "queue_submit wait semaphore is null");
  }
  if (std::ranges::any_of(
        info.signals_, [](semaphore_submit const &signal) -> bool { return signal.semaphore_ == VK_NULL_HANDLE; })) {
    return fail(errc::invalid_argument, "queue_submit signal semaphore is null");
  }

  if (backend != synchronization_backend::legacy) {
    synchronization2_submission const lowered = lower_synchronization2_submit(info);
    VkSubmitInfo2 const submission = lowered.submit_info();
    auto const guard = queue_state.lock();
    if (VkResult const result = dispatch_queue_submit2(procs.queue_submit2_, queue, 1, &submission, info.fence_);
      result != VK_SUCCESS) {
      return fail(result, "vkQueueSubmit2 failed");
    }
    return {};
  }

  VKEXEC_TRY_ASSIGN(lowered, lower_legacy_submit(info, legacy_timeline_submit_info_available));
  legacy_submission_view const view = lowered.make_submit_info(info);
  auto const guard = queue_state.lock();
  if (VkResult const result = dispatch_queue_submit(queue, 1, &view.submit_, info.fence_); result != VK_SUCCESS) {
    return fail(result, "vkQueueSubmit failed");
  }
  return {};
}

}// namespace vkexec::detail
