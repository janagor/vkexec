#ifndef VKEXEC_RECORD_INTO_HPP
#define VKEXEC_RECORD_INTO_HPP

#include <vkexec/pass.hpp>
#include <vkexec/recorded_sequence.hpp>

namespace vkexec {
struct record_into_options
{
  queue_ref queue_;
};

//! Record into an already recording primary command buffer compatible with queue.
//! Caller owns submission, entry/exit synchronization, and completion. Initial
//! image layouts must describe actual entry layouts. No state persists between
//! calls. On recording failure discard/reset cmd before using it again.
template<class Graph>
[[nodiscard]] auto record_into(queue_context &ctx, VkCommandBuffer cmd, Graph &&expression, record_into_options options)
  -> result<recorded_sequence>
{
#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    if (cmd == VK_NULL_HANDLE || options.queue_.queue_ == VK_NULL_HANDLE
        || options.queue_.family_ == VK_QUEUE_FAMILY_IGNORED) {
      return fail(errc::invalid_argument, "record_into requires a context, command buffer and queue");
    }
    if (!detail::same_queue(options.queue_, detail::context_access::queue_info(ctx))) {
      return fail(errc::invalid_argument, "queue does not belong to context");
    }
    auto graph = [&]() -> auto {
      if constexpr (!detail::is_pass_sequence_sender_v<Graph>) {
        auto env = scheduler_env{ .state_ = &ctx };
        return detail::materialize_pass_chain(detail::collect_pass_chain(std::forward<Graph>(expression), env));
      } else {
        return std::forward<Graph>(expression);
      }
    }();
    if (graph.state_ != &ctx) { return fail(errc::invalid_argument, "graph belongs to a different context"); }
    return recorded_sequence::record(ctx, cmd, options.queue_, std::move(graph.steps_));
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    return unexpected(unexpected_exception_error());
  }
#endif
}
}// namespace vkexec
#endif
