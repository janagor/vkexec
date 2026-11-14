#ifndef VKEXEC_DETAIL_PASS_EXECUTION_HPP
#define VKEXEC_DETAIL_PASS_EXECUTION_HPP
#include <vkexec/detail/pass_steps.hpp>
namespace vkexec::detail {
[[nodiscard]] inline auto same_queue(queue_ref lhs, queue_ref rhs) noexcept -> bool
{
  return lhs.queue_ == rhs.queue_ && lhs.family_ == rhs.family_;
}

template<class Steps>
[[nodiscard]] auto
  record_external(context &ctx, VkCommandBuffer cmd, queue_ref queue, Steps &steps, pass_cleanup &cleanup) -> status
{
  if (cmd == VK_NULL_HANDLE || queue.queue_ == VK_NULL_HANDLE || queue.family_ == VK_QUEUE_FAMILY_IGNORED) {
    return fail(errc::invalid_argument, "recording requires a command buffer and queue");
  }
  return record_static_steps(ctx, cmd, cleanup, steps, recording_info(queue));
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

#endif// VKEXEC_DETAIL_PASS_EXECUTION_HPP
