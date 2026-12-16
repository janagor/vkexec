#include "example_error.hpp"
#include "glfw_window.hpp"
#include "vulkan_samples/common/smoke_frames.hpp"

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vkexec/submission_options.hpp>
#include <vkexec_wsi/wsi.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <type_traits>
#include <utility>

namespace {

using vkexec::examples::glfw_window;
using vkexec::examples::swapchain_image;

class semaphore
{
public:
  semaphore(VkDevice device, VkSemaphoreType type)
    : device_(device), handle_(vkexec::examples::require_value(create(device, type)))
  {}

  ~semaphore() { vkDestroySemaphore(device_, handle_, nullptr); }
  semaphore(semaphore const &) = delete;
  auto operator=(semaphore const &) -> semaphore & = delete;
  semaphore(semaphore &&) = delete;
  auto operator=(semaphore &&) -> semaphore & = delete;

  [[nodiscard]] auto get() const noexcept -> VkSemaphore { return handle_; }

private:
  [[nodiscard]] static auto create(VkDevice device, VkSemaphoreType type) -> vkexec::detail::result<VkSemaphore>
  {
    VkSemaphoreTypeCreateInfo const type_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .pNext = nullptr, .semaphoreType = type, .initialValue = 0
    };
    VkSemaphoreCreateInfo const info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type_info, .flags = 0
    };
    VkSemaphore handle = VK_NULL_HANDLE;
    if (auto const status = vkCreateSemaphore(device, &info, nullptr, &handle); status != VK_SUCCESS) {
      return vkexec::detail::fail(
        vkexec::error{ .code_ = vkexec::make_vk_error_code(status), .detail_ = "create example semaphore" });
    }
    return handle;
  }
  VkDevice device_;
  VkSemaphore handle_;
};

auto transition(VkCommandBuffer cmd,
  VkImage image,
  VkImageLayout before,
  VkImageLayout after,
  VkPipelineStageFlags2 source_stage,
  VkAccessFlags2 source_access,
  VkPipelineStageFlags2 destination_stage,
  VkAccessFlags2 destination_access) noexcept -> void
{
  VkImageMemoryBarrier2 const barrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    .pNext = nullptr,
    .srcStageMask = source_stage,
    .srcAccessMask = source_access,
    .dstStageMask = destination_stage,
    .dstAccessMask = destination_access,
    .oldLayout = before,
    .newLayout = after,
    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    .image = image,
    .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1 } };
  VkDependencyInfo info{};
  info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  info.imageMemoryBarrierCount = 1;
  info.pImageMemoryBarriers = &barrier;
  vkCmdPipelineBarrier2(cmd, &info);
}

auto render(VkCommandBuffer cmd, swapchain_image const &image) noexcept -> void
{
  transition(cmd,
    image.image_,
    VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_PIPELINE_STAGE_2_NONE,
    VK_ACCESS_2_NONE,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo color{};
  color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  color.imageView = image.view_;
  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  constexpr VkClearColorValue clear_color{ .float32 = { 0.1F, 0.2F, 0.35F, 1.0F } };
  color.clearValue.color = clear_color;
  VkRenderingInfo rendering{};
  rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  rendering.renderArea = { .offset = { .x = 0, .y = 0 }, .extent = image.extent_ };
  rendering.layerCount = 1;
  rendering.colorAttachmentCount = 1;
  rendering.pColorAttachments = &color;
  vkCmdBeginRendering(cmd, &rendering);
  vkCmdEndRendering(cmd);
  transition(cmd,
    image.image_,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_PIPELINE_STAGE_2_NONE,
    VK_ACCESS_2_NONE);
}

// If rendering failed, establish whether its wait consumed the acquisition.
// If it never submitted, drain the pending acquire signal before teardown.
auto drain_acquisition(vkexec::queue_context const &context,
  VkSemaphore available,
  VkSemaphore rendered,
  std::uint64_t frame) noexcept -> void
{
  std::uint64_t completed{};
  auto status = vkGetSemaphoreCounterValue(context.device(), rendered, &completed);
  if (status == VK_ERROR_DEVICE_LOST || (status == VK_SUCCESS && completed >= frame)) { return; }
  if (status == VK_SUCCESS) {
    VkSemaphoreSubmitInfo const wait{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .pNext = nullptr,
      .semaphore = available,
      .value = 0,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .deviceIndex = 0 };
    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    auto const lock = context.lock_queue();
    status = vkQueueSubmit2(context.queue(), 1, &submit, VK_NULL_HANDLE);
    if (status == VK_SUCCESS) { status = vkQueueWaitIdle(context.queue()); }
    if (status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST) { return; }
  }
  std::cerr << "Cannot retire the pending acquisition on shutdown: " << status << '\n';
  std::abort();
}

auto frame_work(glfw_window &window,
  VkSemaphore available,
  VkSemaphore rendered,
  std::uint64_t frame,
  std::optional<vkexec::wsi::acquired_image> &obligation)
{
  auto const graphics = window.ctx().get_scheduler();
  auto const presenter = window.present_context().get_scheduler();
  // Capture the handle by value in the deferred callbacks.
  // NOLINTNEXTLINE(misc-const-correctness)
  VkSwapchainKHR chain = window.swapchain();

  return vkexec::wsi::acquire_next_image(graphics, chain, available)
         | stdexec::let_value(
           [&, graphics, presenter, chain, available, rendered, frame](vkexec::wsi::acquired_image image) -> auto {
             obligation = image;
             auto const target = window.image_at(image.image_index);
             std::array const waits{ vkexec::semaphore_op{
               .semaphore = available, .value = 0, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
             std::array const signals{ vkexec::semaphore_op{ .semaphore = target.render_finished_,
                                         .value = 0,
                                         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT },
               vkexec::semaphore_op{
                 .semaphore = rendered, .value = frame, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
             return stdexec::schedule(graphics)
                    | vkexec::record([target](VkCommandBuffer cmd) noexcept -> void { render(cmd, target); },
                      { .waits = waits, .signals = signals })
                    | stdexec::let_value([&window, presenter, chain, target]() -> auto {
                        window.acquired_ready(target.index_);
                        std::array const present_waits{ target.render_finished_ };
                        return vkexec::wsi::present(presenter, chain, target.index_, present_waits);
                      });
           })
         | stdexec::then([](VkResult presented) -> vkexec::detail::result<VkResult> { return presented; })
         | stdexec::upon_error([](auto &&failure) -> vkexec::detail::result<VkResult> {
             if constexpr (std::is_same_v<std::remove_cvref_t<decltype(failure)>, vkexec::error>) {
               return vkexec::detail::fail(std::forward<decltype(failure)>(failure));
             } else {
#if VKEXEC_HAS_EXCEPTIONS
               std::rethrow_exception(failure);
#else
               std::terminate();
#endif
             }
           });
}

auto draw(glfw_window &window,
  VkSemaphore available,
  VkSemaphore rendered,
  std::uint64_t frame,
  bool &reported_suboptimal) -> bool
{
  std::optional<vkexec::wsi::acquired_image> obligation;
  auto const drain = [&]() noexcept -> void {
    if (obligation) {
      drain_acquisition(window.ctx(), available, rendered, frame);
      obligation.reset();
    }
  };
  // sync_wait supplies an unstoppable token. Track the obligation anyway and
  // drain before unwinding if render or present construction/execution fails.
#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    auto complete = stdexec::sync_wait(frame_work(window, available, rendered, frame, obligation));
    if (complete) {
      auto &status = std::get<0>(*complete);
      if (status && obligation) {
        window.present_finished(obligation->image_index, *status);
        if (!reported_suboptimal && (obligation->status == VK_SUBOPTIMAL_KHR || *status == VK_SUBOPTIMAL_KHR)) {
          std::clog << "Swapchain is suboptimal; continuing until resize or out-of-date status\n";
          reported_suboptimal = true;
        }
        return true;
      }
      if (!status && status.error().code_ == vkexec::make_vk_error_code(VK_ERROR_OUT_OF_DATE_KHR)) {
        drain();
        window.request_recreation();
        return false;
      }
      drain();
      (void)vkexec::examples::require_value(std::move(status));
    } else if (obligation) {
      drain();
      vkexec::examples::fail_check("frame stopped after acquiring an image");
    }
    return false;
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    drain();
    throw;
  }
#endif
}

auto run(int argc, char const *const *argv) -> int
{
  auto frames = vkexec::examples::smoke_frames::parse(argc, argv);
  vkexec::examples::smoke_frames::reject_other_arguments(argc, argv);
#ifdef __linux__
  // The example reads display configuration before initializing GLFW.
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (frames.automated() && std::getenv("DISPLAY") == nullptr && std::getenv("WAYLAND_DISPLAY") == nullptr) {
    constexpr int skipped = 77;
    std::cout << "WSI smoke skipped: no X11 or Wayland display\n";
    return skipped;
  }
#endif
  glfw_window window({ .title_ = "vkexec WSI frame",
    .validation_layers_ = frames.automated(),
    .dynamic_rendering_ = true,
    .wsi_senders_ = true });
  semaphore const available(window.ctx().device(), VK_SEMAPHORE_TYPE_BINARY);
  semaphore const rendered(window.ctx().device(), VK_SEMAPHORE_TYPE_TIMELINE);
  std::uint64_t frame{};
  bool reported_suboptimal{};
  while (!window.should_close() && frames.should_continue()) {
    window.poll_events();
    if (window.framebuffer_ready() && draw(window, available.get(), rendered.get(), ++frame, reported_suboptimal)) {
      frames.complete_synchronous();
    }
  }
  window.wait_idle();
  frames.verify_complete();
  return 0;
}

}// namespace

auto main(int argc, char const *const *argv) -> int
{
  return vkexec::examples::run_example([argc, argv]() -> int { return run(argc, argv); });
}
