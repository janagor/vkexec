#ifndef VKEXEC_PASS_HPP
#define VKEXEC_PASS_HPP

//! \file
//! Native Vulkan command recording and queue selection.

#include <vkexec/detail/recording_sender.hpp>

namespace vkexec {

//! Selects the queue before the first pass. Mid-sequence selection is a compile-time error.
[[nodiscard]] inline auto on_queue(queue_ref queue) -> detail::expr_closure<detail::on_queue_t, queue_ref>
{ return detail::make_expr_closure(detail::on_queue_t{}, queue); }

/**
 * Records native commands on the Vulkan queue selected by the predecessor.
 *
 * A decayed copy or move of the callable is stored and invoked as an lvalue with a
 * recording `VkCommandBuffer`. The callable returns `void`. Explicit references
 * and captured Vulkan handles remain caller-owned through GPU completion.
 * Sender construction and connection may allocate host storage.
 *
 * Start with `stdexec::schedule(ctx.get_scheduler())`. Consecutive compatible
 * recordings share a command buffer and a submission. A `stdexec::then` can
 * keep the known queue as a new submission boundary. After a sender with an
 * ambiguous queue, use `stdexec::let_value` to choose a scheduler explicitly.
 */
template<class Record>
  requires std::move_constructible<std::decay_t<Record>> && std::constructible_from<std::decay_t<Record>, Record>
           && requires(std::decay_t<Record> &callable, VkCommandBuffer cmd) {
                { std::invoke(callable, cmd) } -> std::same_as<void>;
              }
[[nodiscard]] auto record(Record &&callable) -> detail::record_closure<detail::native_record_step<std::decay_t<Record>>>
{ return { {}, { .record_fn_ = std::forward<Record>(callable) } }; }

}// namespace vkexec

#include <vkexec/detail/pass_lowering.hpp>

#endif// VKEXEC_PASS_HPP
