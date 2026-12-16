#include <stdexec/execution.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec_wsi/wsi.hpp>
#include <vulkan/vulkan_core.h>

#include <utility>

auto connect_wsi(vkexec::scheduler scheduler, VkSwapchainKHR swapchain, VkSemaphore semaphore) -> void
{
  auto acquire = vkexec::wsi::acquire_next_image(scheduler, swapchain, semaphore);
  auto work = std::move(acquire) | stdexec::let_value([&](vkexec::wsi::acquired_image image) {
    return vkexec::wsi::present(scheduler, swapchain, image.image_index, {});
  });
  (void)stdexec::sync_wait(std::move(work));
}

auto main() -> int { return 0; }
