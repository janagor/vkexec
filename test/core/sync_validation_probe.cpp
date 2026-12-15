#include "native_device.hpp"
#include "recording_buffer.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vkexec/queue_context.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>
#include <vkexec/sync_wait.hpp>
#include <vulkan/vk_platform.h>
#include <vulkan/vulkan_core.h>

namespace {
constexpr std::uint32_t first_fill_value = 1;
constexpr std::uint32_t second_fill_value = 2;

auto VKAPI_CALL observe(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
  VkDebugUtilsMessageTypeFlagsEXT message_type,
  VkDebugUtilsMessengerCallbackDataEXT const *data,
  void *user) -> VkBool32
{
  (void)severity;
  (void)message_type;
  if (data != nullptr && data->pMessageIdName != nullptr
      && std::string_view(data->pMessageIdName).find("SYNC-HAZARD") != std::string_view::npos) {
    static_cast<std::atomic<bool> *>(user)->store(true);
  }
  return VK_FALSE;
}
struct messenger
{
  VkInstance instance_{};
  VkDebugUtilsMessengerEXT handle_{};
  PFN_vkDestroyDebugUtilsMessengerEXT destroy_{};
  messenger(VkInstance value, PFN_vkDestroyDebugUtilsMessengerEXT destroy_function)
    : instance_(value), destroy_(destroy_function)
  {}
  messenger(messenger const &) = delete;
  auto operator=(messenger const &) -> messenger & = delete;
  messenger(messenger &&) = delete;
  auto operator=(messenger &&) -> messenger & = delete;
  ~messenger()
  {
    if (handle_ != VK_NULL_HANDLE) { destroy_(instance_, handle_, nullptr); }
  }
};
}// namespace

// This is an opt-in positive-control probe, not a valid graph integration test.
// It deliberately records a hazard, observes validation, then discards the buffer.
auto main() -> int
{
  vkexec::examples::device_options options{};
  options.validation_layers_ = true;
  auto made = vkexec::examples::native_device::make(options);
  if (!made) {
    (void)std::fputs("Validation context unavailable\n", stderr);
    return EXIT_FAILURE;
  }
  auto const queue = made->queue();
  vkexec::queue_context ctx{ made->device(), queue.queue_, queue.family_ };
  // Vulkan entry point loading requires conversion to the extension function pointer type.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
    vkGetInstanceProcAddr(made->instance(), "vkCreateDebugUtilsMessengerEXT"));
  // Vulkan entry point loading requires conversion to the extension function pointer type.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
    vkGetInstanceProcAddr(made->instance(), "vkDestroyDebugUtilsMessengerEXT"));
  if (create == nullptr || destroy == nullptr) { return EXIT_FAILURE; }
  std::atomic<bool> detected{};
  messenger debug{ made->instance(), destroy };
  VkDebugUtilsMessengerCreateInfoEXT info{};
  info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
  info.pfnUserCallback = observe;
  info.pUserData = &detected;
  if (create(made->instance(), &info, nullptr, &debug.handle_) != VK_SUCCESS) { return EXIT_FAILURE; }
  auto allocated = vkexec::test::recording_buffer::make(made->physical_device(), ctx.device());
  if (!allocated) { return EXIT_FAILURE; }
  auto buffer = std::move(*allocated);
  auto opened = vkexec::detail::submit_scope::open(ctx);
  if (!opened) { return EXIT_FAILURE; }
  auto scope = vkexec::expected_take(opened);
  vkCmdFillBuffer(scope.cmd_, buffer->buffer_, 0, buffer->byte_size, first_fill_value);
  vkCmdFillBuffer(scope.cmd_, buffer->buffer_, 0, buffer->byte_size, second_fill_value);
  if (vkResetCommandBuffer(scope.cmd_, 0) != VK_SUCCESS) { return EXIT_FAILURE; }
  if (!detected.load()) {
    (void)std::fputs("Synchronization validation was NOT observed\n", stderr);
    return EXIT_FAILURE;
  }
  (void)std::puts("SYNCVAL_PROBE_CONFIRMED: intentional unsubmitted WAW hazard detected");
  return EXIT_SUCCESS;
}
