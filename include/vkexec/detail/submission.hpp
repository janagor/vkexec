#ifndef VKEXEC_DETAIL_SUBMISSION_HPP
#define VKEXEC_DETAIL_SUBMISSION_HPP

#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/device_procs.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>

#include <cstdint>
#include <vector>

namespace vkexec::detail {

struct legacy_submission_view;

struct legacy_submission
{
  std::vector<VkSemaphore> wait_semaphores_;
  std::vector<VkPipelineStageFlags> wait_stages_;
  std::vector<std::uint64_t> wait_values_;
  std::vector<VkSemaphore> signal_semaphores_;
  std::vector<std::uint64_t> signal_values_;
  bool legacy_timeline_submit_info_available_{ false };

  [[nodiscard]] auto make_submit_info(queue_submit const &info) const noexcept -> legacy_submission_view;
};

// Owns the Vulkan submit structs, but borrows arrays from legacy_submission
// and queue_submit; both must outlive this view.
struct legacy_submission_view
{
  VkTimelineSemaphoreSubmitInfo timeline_{};
  VkSubmitInfo submit_{};

  legacy_submission_view(legacy_submission const &lowered, queue_submit const &info) noexcept;
  ~legacy_submission_view() = default;
  legacy_submission_view(legacy_submission_view const &) = delete;
  auto operator=(legacy_submission_view const &) -> legacy_submission_view & = delete;
  legacy_submission_view(legacy_submission_view &&) = delete;
  auto operator=(legacy_submission_view &&) -> legacy_submission_view & = delete;
};

struct synchronization2_submission
{
  std::vector<VkCommandBufferSubmitInfo> commands_;
  std::vector<VkSemaphoreSubmitInfo> waits_;
  std::vector<VkSemaphoreSubmitInfo> signals_;

  [[nodiscard]] auto submit_info() const noexcept -> VkSubmitInfo2;
};

[[nodiscard]] auto lower_synchronization2_submit(queue_submit const &info) -> synchronization2_submission;
[[nodiscard]] auto lower_legacy_submit(queue_submit const &info, bool legacy_timeline_submit_info_available)
  -> result<legacy_submission>;
[[nodiscard]] auto legacy_wait_stage(VkPipelineStageFlags2 stage) -> result<VkPipelineStageFlags>;
[[nodiscard]] auto legacy_signal_stage(VkPipelineStageFlags2 stage) -> status;
[[nodiscard]] auto submit(queue_submit const &info,
  VkQueue queue,
  synchronization_backend backend,
  bool legacy_timeline_submit_info_available,
  device_procs const &procs,
  queue_synchronization_state &queue_state) -> status;

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_SUBMISSION_HPP
