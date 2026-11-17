#include "vkexec/detail/test_vulkan_dispatch.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/presentation_abort_state.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_graphics/swapchain.hpp>
#include <vulkan/vulkan_core.h>

namespace vkexec {

namespace {
  constexpr std::uint32_t framebuffer_attachment_count = 2;
}// namespace

auto owned::presenter::resize(std::uint32_t width, std::uint32_t height) -> status
{
  if (frame_open_) { return fail(errc::invalid_argument, "resize called while a frame is open"); }
  if (width == 0 || height == 0) {
    suspended_ = true;
    resize_required_ = true;
    return {};
  }
  if (!resize_required_ && !suspended_ && width == cfg_.width_ && height == cfg_.height_) { return {}; }
  return recreate_swapchain(width, height);
}

auto owned::presenter::recreate_swapchain(std::uint32_t width, std::uint32_t height) -> status
{
  cfg_.width_ = width;
  cfg_.height_ = height;

  // Idle before destroying framebuffers/views that may still be referenced by in-flight frames.
  if (VkResult const idle = vkDeviceWaitIdle(ctx_->device()); idle != VK_SUCCESS) {
    return fail(idle, "vkDeviceWaitIdle failed before swapchain recreation");
  }

  if (draw_sync_invalidated_) {
    VKEXEC_TRY(replace_abandoned_frame_sync());
    draw_sync_invalidated_ = false;
  }

  for (VkFramebuffer framebuffer : framebuffers_) {
    if (framebuffer != VK_NULL_HANDLE) { vkDestroyFramebuffer(ctx_->device(), framebuffer, nullptr); }
  }
  framebuffers_.clear();
  destroy_depth_resources();

  if (auto swapchain = create_swapchain(); !swapchain) { return fail(swapchain); }
  if (auto depth = create_depth_resources(); !depth) { return fail(depth); }
  if (auto framebuffers = create_framebuffers(); !framebuffers) { return fail(framebuffers); }
  suspended_ = false;
  resize_required_ = false;
  return {};
}

auto owned::presenter::acquire_frame() -> result<std::optional<acquired_frame>>
{
  if (frame_open_) { return fail(errc::invalid_argument, "acquire_frame called while a frame is already open"); }
  if (suspended_ || resize_required_) { return std::optional<acquired_frame>{}; }
  if (!swapchain_) { return fail(errc::invalid_argument, "acquire_frame requires a swapchain"); }
  swapchain &active_swapchain = *swapchain_;

  auto &sync = frames_.at(frame_index_);
  if (VkResult const wait_result = vkWaitForFences(ctx_->device(), 1, &sync.in_flight_, VK_TRUE, UINT64_MAX);
    wait_result != VK_SUCCESS) {
    return fail(wait_result, "vkWaitForFences failed");
  }

  if (auto previous = sync.draw_completion_.lock(); previous && !previous->released_.load(std::memory_order_acquire)) {
    // GPU retirement does not mean the completion worker has observed it yet.
    // Keep that generation signaled and alive for its registration. This slot
    // gets a fresh fence, with no wait for worker progress or terminal callbacks.
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence replacement{ VK_NULL_HANDLE };
    if (VkResult const created = vkCreateFence(ctx_->device(), &info, nullptr, &replacement); created != VK_SUCCESS) {
      return fail(created, "vkCreateFence failed before frame-slot reuse");
    }
    // The slot fence just retired, so all image references to it are satisfied.
    std::ranges::replace(images_in_flight_, sync.in_flight_, VkFence{ VK_NULL_HANDLE });
    previous->owns_fence_ = true;
    sync.in_flight_ = replacement;
    sync.draw_completion_.reset();
  }

  auto acquired = active_swapchain.acquire_next_image(sync.image_available_);
  if (!acquired) { return fail(acquired); }
  if (!acquired->has_value()) {
    resize_required_ = true;
    return std::optional<acquired_frame>{};
  }
  std::uint32_t const image_index = **acquired;

  // Wait if a previous frame is still using this swapchain image.
  if (images_in_flight_.at(image_index) != VK_NULL_HANDLE) {
    if (VkResult const wait_result =
          vkWaitForFences(ctx_->device(), 1, &images_in_flight_.at(image_index), VK_TRUE, UINT64_MAX);
      wait_result != VK_SUCCESS) {
      return fail(wait_result, "vkWaitForFences failed (swapchain image in flight)");
    }
  }
  images_in_flight_.at(image_index) = sync.in_flight_;

  current_image_index_ = image_index;
  frame_open_ = true;
  recording_open_ = false;
  acquired_wait_consumed_ = false;
  return acquired_frame{ .image_ = active_swapchain.image_at(image_index),
    .image_view_ = active_swapchain.image_view_at(image_index),
    .framebuffer_ = framebuffers_.at(image_index),
    .extent_ = extent(),
    .image_index_ = image_index };
}

auto owned::presenter::begin_frame() -> result<std::optional<frame>>
{
  VKEXEC_TRY_ASSIGN(acquired, acquire_frame());
  if (!acquired) { return std::optional<frame>{}; }
  VkFence fence = frames_.at(frame_index_).in_flight_;
  if (VkResult const reset_result = vkResetFences(ctx_->device(), 1, &fence); reset_result != VK_SUCCESS) {
    if (auto abandoned = abandon_frame(*acquired); !abandoned) { return fail(abandoned); }
    return fail(reset_result, "vkResetFences failed");
  }
  VkCommandBuffer cmd = command_buffers_.at(frame_index_);
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  if (VkResult const begin_result = vkBeginCommandBuffer(cmd, &begin_info); begin_result != VK_SUCCESS) {
    if (auto abandoned = abandon_frame(*acquired); !abandoned) { return fail(abandoned); }
    return fail(begin_result, "vkBeginCommandBuffer failed");
  }
  recording_open_ = true;
  return frame{ .command_buffer_ = cmd,
    .framebuffer_ = acquired->framebuffer_,
    .extent_ = acquired->extent_,
    .image_index_ = acquired->image_index_ };
}

auto owned::presenter::end_frame(frame const &drawn, present_options options) -> result<VkFence>
{ return end_frame(drawn, frame_submit_options{}, options); }

auto owned::presenter::end_frame(frame const &drawn, frame_submit_options submit_options, present_options options)
  -> result<VkFence>
{
  if (recording_open_) { VKEXEC_TRY(finish_frame_recording(drawn)); }
  VKEXEC_TRY_ASSIGN(sync, submission_sync(drawn));
  std::array<VkCommandBuffer, 1> const commands{ drawn.command_buffer_ };
  std::vector<semaphore_submit> waits;
  waits.reserve(1 + submit_options.waits_.size());
  waits.push_back(sync.image_available_wait_);
  waits.insert(waits.end(), submit_options.waits_.begin(), submit_options.waits_.end());
  std::array<semaphore_submit, 1> const signals{ sync.render_finished_signal_ };
  VKEXEC_TRY(ctx_->submit(queue_submit{ .command_buffers_ = commands,
    .waits_ = waits,
    .signals_ = signals,
    .fence_ = sync.fence_,
    .queue_ = ctx_->graphics_queue() }));

  return present_submitted(drawn, options);
}

auto owned::presenter::finish_frame_recording(frame const &drawn) -> status
{
  VKEXEC_TRY(validate_current_frame(drawn));
  if (!recording_open_) { return fail(errc::invalid_argument, "frame command buffer is not recording"); }
  if (VkResult const result = detail::dispatch_end_command_buffer(ctx_->device(), drawn.command_buffer_);
    result != VK_SUCCESS) {
    return fail(result, "vkEndCommandBuffer failed");
  }
  recording_open_ = false;
  return {};
}

auto owned::presenter::validate_current_frame(frame const &drawn) const -> status
{
  if (drawn.command_buffer_ != command_buffers_.at(frame_index_)) {
    return fail(errc::invalid_argument, "operation requires the current open frame");
  }
  return validate_current_frame(
    acquired_frame{ .framebuffer_ = drawn.framebuffer_, .extent_ = drawn.extent_, .image_index_ = drawn.image_index_ });
}

auto owned::presenter::validate_current_frame(acquired_frame const &drawn) const -> status
{
  if (!frame_open_ || !swapchain_ || drawn.image_index_ != current_image_index_
      || drawn.framebuffer_ != framebuffers_.at(current_image_index_) || drawn.extent_.width != extent().width
      || drawn.extent_.height != extent().height
      || (drawn.image_ != VK_NULL_HANDLE && drawn.image_ != swapchain_->image_at(current_image_index_))
      || (drawn.image_view_ != VK_NULL_HANDLE
          && drawn.image_view_ != swapchain_->image_view_at(current_image_index_))) {
    return fail(errc::invalid_argument, "operation requires the current open frame");
  }
  return {};
}

auto owned::presenter::submission_sync(frame const &drawn) const -> result<frame_submit_sync>
{
  VKEXEC_TRY(validate_current_frame(drawn));
  return submission_sync(
    acquired_frame{ .framebuffer_ = drawn.framebuffer_, .extent_ = drawn.extent_, .image_index_ = drawn.image_index_ });
}

auto owned::presenter::submission_sync(acquired_frame const &drawn) const -> result<frame_submit_sync>
{
  VKEXEC_TRY(validate_current_frame(drawn));
  frame_sync const &sync = frames_.at(frame_index_);
  return frame_submit_sync{
    .image_available_wait_ =
      semaphore_submit{ .semaphore_ = sync.image_available_, .stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT },
    .render_finished_signal_ = semaphore_submit{ .semaphore_ = render_finished_.at(current_image_index_) },
    .fence_ = sync.in_flight_,
  };
}

auto owned::presenter::present_submitted(frame const &drawn, present_options options) -> result<VkFence>
{
  VKEXEC_TRY(validate_current_frame(drawn));
  if (recording_open_) { return fail(errc::invalid_argument, "frame command buffer is still recording"); }
  return present_submitted(
    acquired_frame{ .framebuffer_ = drawn.framebuffer_, .extent_ = drawn.extent_, .image_index_ = drawn.image_index_ },
    options);
}

auto owned::presenter::present_submitted(acquired_frame const &drawn, present_options options) -> result<VkFence>
{
  VKEXEC_TRY(validate_current_frame(drawn));
  if (recording_open_) { return fail(errc::invalid_argument, "frame command buffer is still recording"); }
  VKEXEC_TRY_ASSIGN(sync, submission_sync(drawn));
  if (!swapchain_) { return fail(errc::invalid_argument, "present_submitted requires a swapchain"); }
  swapchain &active_swapchain = *swapchain_;

  std::array<VkSemaphore, 1> const wait_semaphores{ sync.render_finished_signal_.semaphore_ };
  auto present_result = active_swapchain.present(current_image_index_, wait_semaphores, options);
  if (!present_result) { return fail(present_result); }
  if (!*present_result) { resize_required_ = true; }

  // Caller may enqueue_borrowed_fence_wait on this fence; presenter retains ownership.
  VkFence submitted = sync.fence_;
  frame_index_ = (frame_index_ + 1) % static_cast<std::uint32_t>(frames);
  frame_open_ = false;
  recording_open_ = false;
  acquired_wait_consumed_ = false;
  return submitted;
}

auto owned::presenter::track_draw_completion(
  std::shared_ptr<detail::draw_fence_registration> const &registration) noexcept -> void
{
  // Only draw_backend calls this, immediately after a successful begin_frame.
  auto &sync = frames_.at(frame_index_);
  registration->fence_ = sync.in_flight_;
  sync.draw_completion_ = registration;
}

auto owned::presenter::prepare_draw_abort(frame const &drawn) -> status
{
  VKEXEC_TRY(validate_current_frame(drawn));
  // The failed draw was never submitted, so resetting an open/invalid recording
  // is safe. Reuse its acquired image and semaphores in a valid clear submission.
  return record_abandoned_frame();
}

auto owned::presenter::invalidate_draw_frame(frame const &drawn) noexcept -> void
{
  if (!frame_open_ || drawn.image_index_ != current_image_index_) { return; }
  frame_open_ = false;
  recording_open_ = false;
  acquired_wait_consumed_ = false;
  resize_required_ = true;
  draw_sync_invalidated_ = true;
}

auto owned::presenter::abandon_frame(acquired_frame const &drawn, presentation_abort_state state) -> status
{
  VKEXEC_TRY(validate_current_frame(drawn));
  if (recording_open_) { return fail(errc::invalid_argument, "cannot abandon a recording frame"); }
  if (VkResult const idle = vkDeviceWaitIdle(ctx_->device()); idle != VK_SUCCESS) {
    return fail(idle, "vkDeviceWaitIdle failed while abandoning frame");
  }
  if (state == presentation_abort_state::acquired_only && !acquired_wait_consumed_) {
    VKEXEC_TRY(consume_acquired_image_wait());
    acquired_wait_consumed_ = true;
  }
  if (state == presentation_abort_state::final_submit_completed) {
    VKEXEC_TRY(replace_abandoned_frame_sync());
    frame_open_ = false;
    acquired_wait_consumed_ = false;
    cleanup_swapchain();
    resize_required_ = true;
    return {};
  }
  if (!swapchain_.has_value()) { return fail(errc::invalid_argument, "abandon_frame requires a swapchain"); }
  auto presented = swapchain_.value().present(current_image_index_, {});
  if (VkResult const idle = vkDeviceWaitIdle(ctx_->device()); idle != VK_SUCCESS) {
    return fail(idle, "vkDeviceWaitIdle failed after abandoned frame presentation");
  }
  VKEXEC_TRY(replace_abandoned_frame_sync());
  frame_open_ = false;
  acquired_wait_consumed_ = false;
  if (!presented || !*presented) {
    cleanup_swapchain();
    resize_required_ = true;
    if (!presented) { return fail(presented); }
  }
  return {};
}

auto owned::presenter::record_abandoned_frame() -> status
{
  VkCommandBuffer cmd = command_buffers_.at(frame_index_);
  if (VkResult const reset = vkResetCommandBuffer(cmd, 0); reset != VK_SUCCESS) {
    return fail(reset, "vkResetCommandBuffer failed while abandoning frame");
  }
  recording_open_ = false;
  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  if (VkResult const begun = vkBeginCommandBuffer(cmd, &begin_info); begun != VK_SUCCESS) {
    return fail(begun, "vkBeginCommandBuffer failed while abandoning frame");
  }
  recording_open_ = true;
  std::array<VkClearValue, framebuffer_attachment_count> const clears{
    VkClearValue{ .color = VkClearColorValue{ .float32 = { 0.0F, 0.0F, 0.0F, 1.0F } } },
    VkClearValue{ .depthStencil = VkClearDepthStencilValue{ .depth = 1.0F, .stencil = 0 } },
  };
  VkRenderPassBeginInfo render_begin{};
  render_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  render_begin.renderPass = render_pass_;
  render_begin.framebuffer = framebuffers_.at(current_image_index_);
  render_begin.renderArea.extent = extent();
  render_begin.clearValueCount = static_cast<std::uint32_t>(clears.size());
  render_begin.pClearValues = clears.data();
  vkCmdBeginRenderPass(cmd, &render_begin, VK_SUBPASS_CONTENTS_INLINE);
  vkCmdEndRenderPass(cmd);
  if (VkResult const ended = detail::dispatch_end_command_buffer(ctx_->device(), cmd); ended != VK_SUCCESS) {
    return fail(ended, "vkEndCommandBuffer failed while abandoning frame");
  }
  recording_open_ = false;
  return {};
}

auto owned::presenter::consume_acquired_image_wait() -> status
{
  VKEXEC_TRY(record_abandoned_frame());
  VkCommandBuffer cmd = command_buffers_.at(frame_index_);
  VkFenceCreateInfo consume_info{};
  consume_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence consumed{ VK_NULL_HANDLE };
  if (VkResult const created = vkCreateFence(ctx_->device(), &consume_info, nullptr, &consumed);
    created != VK_SUCCESS) {
    return fail(created, "vkCreateFence failed while abandoning frame");
  }
  std::array<VkCommandBuffer, 1> const commands{ cmd };
  std::array<semaphore_submit, 1> const waits{ semaphore_submit{
    .semaphore_ = frames_.at(frame_index_).image_available_ } };
  auto submitted = ctx_->submit(queue_submit{
    .command_buffers_ = commands, .waits_ = waits, .fence_ = consumed, .queue_ = ctx_->graphics_queue() });
  if (!submitted) {
    vkDestroyFence(ctx_->device(), consumed, nullptr);
    return fail(submitted);
  }
  VkResult const waited = vkWaitForFences(ctx_->device(), 1, &consumed, VK_TRUE, UINT64_MAX);
  vkDestroyFence(ctx_->device(), consumed, nullptr);
  if (waited != VK_SUCCESS) { return fail(waited, "vkWaitForFences failed while abandoning frame"); }
  return {};
}

auto owned::presenter::replace_abandoned_frame_sync() -> status
{
  VkSemaphoreCreateInfo semaphore_info{};
  semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  VkSemaphore image_available{ VK_NULL_HANDLE };
  VkSemaphore render_finished{ VK_NULL_HANDLE };
  VkFence in_flight{ VK_NULL_HANDLE };
  auto cleanup = [&]() -> void {
    if (image_available != VK_NULL_HANDLE) { vkDestroySemaphore(ctx_->device(), image_available, nullptr); }
    if (render_finished != VK_NULL_HANDLE) { vkDestroySemaphore(ctx_->device(), render_finished, nullptr); }
    if (in_flight != VK_NULL_HANDLE) { vkDestroyFence(ctx_->device(), in_flight, nullptr); }
  };
  if (VkResult const created = vkCreateSemaphore(ctx_->device(), &semaphore_info, nullptr, &image_available);
    created != VK_SUCCESS) {
    return fail(created, "vkCreateSemaphore failed while abandoning frame");
  }
  if (VkResult const created = vkCreateSemaphore(ctx_->device(), &semaphore_info, nullptr, &render_finished);
    created != VK_SUCCESS) {
    cleanup();
    return fail(created, "vkCreateSemaphore failed while abandoning frame");
  }
  if (VkResult const created = vkCreateFence(ctx_->device(), &fence_info, nullptr, &in_flight); created != VK_SUCCESS) {
    cleanup();
    return fail(created, "vkCreateFence failed while abandoning frame");
  }

  auto &sync = frames_.at(frame_index_);
  std::ranges::replace(images_in_flight_, sync.in_flight_, VkFence{ VK_NULL_HANDLE });
  vkDestroySemaphore(ctx_->device(), sync.image_available_, nullptr);
  vkDestroySemaphore(ctx_->device(), render_finished_.at(current_image_index_), nullptr);
  vkDestroyFence(ctx_->device(), sync.in_flight_, nullptr);
  sync.image_available_ = image_available;
  sync.in_flight_ = in_flight;
  sync.draw_completion_.reset();
  render_finished_.at(current_image_index_) = render_finished;
  return {};
}

}// namespace vkexec
