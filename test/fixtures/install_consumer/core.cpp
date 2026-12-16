#include <stdexec/execution.hpp>
#include <vkexec/execution.hpp>

#include <utility>
#include <vulkan/vulkan_core.h>

// CI can link the complete sender path even when no Vulkan device is present.
auto run_recording(VkDevice device, VkQueue queue, std::uint32_t family) -> void
{
  vkexec::queue_context context{ device, queue, family };
  auto work = stdexec::schedule(context.get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) {});
  auto completion = stdexec::sync_wait(std::move(work) | stdexec::upon_error([](auto const &) noexcept {}));
  (void)completion;
}

auto main() -> int { return 0; }
