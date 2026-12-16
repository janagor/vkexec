#ifndef VKEXEC_EXAMPLES_GLFW_WINDOW_HPP
#define VKEXEC_EXAMPLES_GLFW_WINDOW_HPP

#include <vkexec/queue_context.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>
#include <optional>

struct GLFWwindow;

namespace vkexec::examples {

struct swapchain_image
{
  std::uint32_t index_{};
  VkImage image_{ VK_NULL_HANDLE };
  VkImageView view_{ VK_NULL_HANDLE };
  VkFramebuffer framebuffer_{ VK_NULL_HANDLE };
  VkExtent2D extent_{};
  // Separate async submissions can signal this semaphore. Reacquiring this image
  // and waiting for acquisition makes its previous present wait safe to reuse.
  VkSemaphore render_finished_{ VK_NULL_HANDLE };
};

class glfw_window
{
public:
  static constexpr std::uint32_t default_width = 800;
  static constexpr std::uint32_t default_height = 600;

  struct config
  {
    std::uint32_t width_{ default_width };
    std::uint32_t height_{ default_height };
    char const *title_{ "vkexec" };
    bool validation_layers_{ false };
    bool dynamic_rendering_{ false };
    bool shader_demote_{ false };
    bool compute_on_graphics_{ false };
    bool async_present_{ false };
    bool wsi_senders_{ false };
    bool depth_{ false };
    VkPhysicalDeviceFeatures features_{};
  };

  explicit glfw_window(config const &cfg);
  ~glfw_window();
  glfw_window(glfw_window const &) = delete;
  auto operator=(glfw_window const &) -> glfw_window & = delete;
  glfw_window(glfw_window &&) = delete;
  auto operator=(glfw_window &&) -> glfw_window & = delete;

  [[nodiscard]] auto ctx() const noexcept -> queue_context &;
  [[nodiscard]] auto physical_device() const noexcept -> VkPhysicalDevice;
  [[nodiscard]] auto compute_context() const noexcept -> queue_context &;
  [[nodiscard]] auto present_context() const noexcept -> queue_context &;
  [[nodiscard]] auto native_window() const noexcept -> GLFWwindow *;
  [[nodiscard]] auto should_close() const noexcept -> bool;
  [[nodiscard]] auto extent() const noexcept -> VkExtent2D;
  [[nodiscard]] auto render_pass() const noexcept -> VkRenderPass;
  [[nodiscard]] auto swapchain() const noexcept -> VkSwapchainKHR;
  [[nodiscard]] auto framebuffer_ready() const noexcept -> bool;
  [[nodiscard]] auto image_at(std::uint32_t index) const -> swapchain_image;

  auto poll_events() -> void;
  // Waits for the native acquisition fence before returning a renderable image.
  [[nodiscard]] auto acquire() -> std::optional<swapchain_image>;
  auto present(swapchain_image const &image, VkSemaphore wait = VK_NULL_HANDLE) -> void;
  auto acquired_ready(std::uint32_t index) noexcept -> void;
  auto present_finished(std::uint32_t index, VkResult status) -> void;
  auto request_recreation() noexcept -> void;
  auto wait_idle() const -> void;

private:
  struct state;
  std::unique_ptr<state> state_;
};

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_GLFW_WINDOW_HPP
