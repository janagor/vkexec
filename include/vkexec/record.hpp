#ifndef VKEXEC_RECORD_HPP
#define VKEXEC_RECORD_HPP

//! \file
//! Native Vulkan command recording.

#include <vkexec/detail/recording_sender.hpp>

namespace vkexec {

namespace detail {
  template<class Record>
  concept native_record_callable =
    std::move_constructible<std::decay_t<Record>> && std::constructible_from<std::decay_t<Record>, Record>
    && requires(std::decay_t<Record> &callable, VkCommandBuffer cmd) {
         { std::invoke(callable, cmd) } -> std::same_as<void>;
       };
}// namespace detail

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
template<detail::native_record_callable Record>
[[nodiscard]] auto record(Record &&callable) -> detail::record_closure<detail::native_record_step<std::decay_t<Record>>>
{ return { {}, { .record_fn_ = std::forward<Record>(callable) } }; }

/**
 * Starts a recording batch with explicit Vulkan semaphore waits and signals.
 *
 * Copies the entries before returning. Copying a copyable closure or sender
 * also copies its descriptors. The submission borrows the Vulkan semaphores.
 * The caller specifies valid stages, values, and ordering and keeps each
 * semaphore alive until all of its Vulkan uses have completed.
 * Further plain records may fuse into the batch.
 */
template<detail::native_record_callable Record>
[[nodiscard]] auto record(Record &&callable, submission_options options)
  -> detail::record_closure<detail::configured_record_step<detail::native_record_step<std::decay_t<Record>>>>
{ return { {}, { { .record_fn_ = std::forward<Record>(callable) }, detail::owned_submission_sync{ options } } }; }

}// namespace vkexec

#include <vkexec/detail/pass_lowering.hpp>

#endif// VKEXEC_RECORD_HPP
