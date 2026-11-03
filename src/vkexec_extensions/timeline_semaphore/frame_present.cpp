#include <vkexec_extensions/timeline_semaphore/frame_present.hpp>

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec_extensions/timeline_semaphore/frame_ring.hpp>
#include <vkexec_graphics/swapchain.hpp>

#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <span>

namespace vkexec {

auto acquire_present_frame(owned::frame_ring &ring,
  owned::swapchain &chain,
  std::size_t slot,
  VkPipelineStageFlags2 acquire_wait_stage) -> result<present_acquire_result>
{
  VKEXEC_TRY(ring.wait_slot(slot));

  // Acquire signals the per-slot binary semaphore that make_submit_sync waits on.
  auto acquire_sem = ring.acquire_semaphore(slot);
  if (!acquire_sem) { return fail(acquire_sem); }

  auto image_index = chain.acquire_next_image(*acquire_sem);
  if (!image_index) { return fail(image_index); }
  if (!image_index->has_value()) { return present_acquire_result{ .status_ = present_acquire_status::needs_recreate }; }

  auto const timeline_value = ring.allocate_signal_value();
  auto submit_sync = ring.make_submit_sync(slot, **image_index, timeline_value, acquire_wait_stage);
  if (!submit_sync) { return fail(submit_sync); }

  return present_acquire_result{
    .status_ = present_acquire_status::ready,
    .frame_ =
      acquired_present_frame{
        .slot_ = slot,
        .image_index_ = **image_index,
        .timeline_value_ = timeline_value,
        .submit_sync_ = *submit_sync,
      },
  };
}

auto submit_and_present(context &ctx,
  owned::frame_ring &ring,
  owned::swapchain &chain,
  acquired_present_frame const &frame,
  std::span<VkCommandBuffer const> command_buffers,
  present_options options) -> result<bool>
{
  VkQueue submit_queue = ctx.graphics_queue() != VK_NULL_HANDLE ? ctx.graphics_queue() : ctx.present_queue();
  if (submit_queue == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "submit_and_present requires a graphics or present queue");
  }

  VKEXEC_TRY(ctx.submit(queue_submit{
    .command_buffers_ = command_buffers,
    .waits_ = frame.submit_sync_.waits_,
    .signals_ = frame.submit_sync_.signals_,
    .queue_ = submit_queue,
  }));
  // Record completion before present so a later wait_slot sees this submit's timeline value.
  VKEXEC_TRY(ring.mark_submitted(frame.slot_, frame.image_index_, frame.timeline_value_));

  auto const finished = ring.render_finished_semaphore(frame.image_index_);
  if (!finished) { return fail(finished); }
  std::array<VkSemaphore, 1> const present_waits{ *finished };
  return chain.present(frame.image_index_, present_waits, options);
}

}// namespace vkexec
