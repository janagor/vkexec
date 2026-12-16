#ifndef VKEXEC_WSI_HPP
#define VKEXEC_WSI_HPP

//! \file
//! Asynchronous image acquisition and presentation over caller-owned Vulkan objects.

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/detail/stop.hpp>
#include <vkexec/error.hpp>
#include <vkexec/scheduler.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace vkexec::wsi {

// Match the field names of the WSI API and submission_options.
// NOLINTBEGIN(readability-identifier-naming)
struct acquired_image
{
  std::uint32_t image_index{};
  VkResult status{ VK_SUCCESS };
};
// NOLINTEND(readability-identifier-naming)

namespace detail {
  struct acquire_request
  {
    VkSwapchainKHR swapchain_;
    VkSemaphore available_;
  };

  struct present_request
  {
    VkSwapchainKHR swapchain_;
    std::uint32_t index_{};
    std::vector<VkSemaphore> waits_;
  };

  [[nodiscard]] auto try_acquire(queue_context &context, acquire_request const &request) noexcept -> acquired_image;
  [[nodiscard]] auto call_present(queue_context &context, present_request const &request)
    -> vkexec::detail::result<VkResult>;

  template<class Value, class... Other>
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(Value),
    stdexec::set_error_t(error),
#if VKEXEC_HAS_EXCEPTIONS
    stdexec::set_error_t(std::exception_ptr),
#endif
    Other...>;

  template<class Request> struct sender
  {
    using sender_concept = stdexec::sender_t;
    static constexpr bool acquisition = std::is_same_v<Request, acquire_request>;
    using completion_signatures = std::conditional_t<acquisition,
      detail::completion_signatures<acquired_image, stdexec::set_stopped_t()>,
      detail::completion_signatures<VkResult>>;

    queue_context *state_;
    Request request_{};

    template<class Receiver> struct operation
    {
      queue_context *state_;
      Request request_{};
      Receiver receiver_;

      auto enqueue(std::chrono::milliseconds delay = {}) noexcept -> void
      {
        vkexec::detail::dispatch_host(state_, receiver_, [this]() noexcept -> void { run(); }, delay);
      }

      auto start() noexcept -> void { enqueue(); }

      auto run() noexcept -> void
      {
        if constexpr (acquisition) {
          if (vkexec::detail::receiver_stop_requested(receiver_)) {
            stdexec::set_stopped(std::move(receiver_));
            return;
          }
          auto const acquired = try_acquire(*state_, request_);
          if (acquired.status == VK_NOT_READY || acquired.status == VK_TIMEOUT) {
            enqueue(std::chrono::milliseconds{ 1 });
          } else if (acquired.status == VK_SUCCESS || acquired.status == VK_SUBOPTIMAL_KHR) {
            stdexec::set_value(std::move(receiver_), acquired_image{ acquired });
          } else {
            stdexec::set_error(
              std::move(receiver_), error{ .code_ = make_vk_error_code(acquired.status), .detail_ = {} });
          }
        } else {
#if VKEXEC_HAS_EXCEPTIONS
          try {
#endif
            auto presented = call_present(*state_, request_);
            if (presented) {
              stdexec::set_value(std::move(receiver_), std::move(*presented));
            } else {
              stdexec::set_error(std::move(receiver_), std::move(presented.error()));
            }
#if VKEXEC_HAS_EXCEPTIONS
          } catch (...) {
            stdexec::set_error(std::move(receiver_), std::current_exception());
          }
#endif
        }
      }
    };

    template<class Receiver> [[nodiscard]] auto connect(Receiver receiver) const & -> operation<Receiver>
    { return { .state_ = state_, .request_ = request_, .receiver_ = std::move(receiver) }; }

    template<class Receiver> [[nodiscard]] auto connect(Receiver receiver) && -> operation<Receiver>
    { return { .state_ = state_, .request_ = std::move(request_), .receiver_ = std::move(receiver) }; }
  };
}// namespace detail

/**
 * Lazily acquire an image using an unsignaled binary semaphore. The application
 * serializes conflicting host accesses to the swapchain and semaphore and
 * keeps them alive through their Vulkan uses. VK_KHR_swapchain must be enabled.
 *
 * The host worker tries with timeout zero and defers retries by at least 1 ms.
 * Stop is checked before each attempt. A successful attempt transfers the
 * image obligation to the caller even if stop raced with it. Wait on
 * `image_available` before using the image.
 */
[[nodiscard]] auto acquire_next_image(scheduler queue, VkSwapchainKHR swapchain, VkSemaphore image_available) noexcept
  -> detail::sender<detail::acquire_request>;

/**
 * Lazily queue a presentation of one image in VK_IMAGE_LAYOUT_PRESENT_SRC_KHR.
 * The application supplies a present-capable queue and owns the swapchain,
 * image and wait semaphores. Waits are copied during sender construction.
 * Each binary wait must reference an already submitted signal with its
 * dependencies submitted. VK_KHR_swapchain must be enabled.
 *
 * Once started, present ignores stop requests. Value completion reports
 * VK_SUCCESS or VK_SUBOPTIMAL_KHR when the host call returns. It establishes
 * neither display completion nor safe reuse or destruction of the semaphore.
 */
[[nodiscard]] auto present(scheduler queue,
  VkSwapchainKHR swapchain,
  std::uint32_t image_index,
  std::span<VkSemaphore const> wait_semaphores) -> detail::sender<detail::present_request>;

}// namespace vkexec::wsi

#endif// VKEXEC_WSI_HPP
