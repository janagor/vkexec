#ifndef VKEXEC_EXAMPLES_NATIVE_DEVICE_HPP
#define VKEXEC_EXAMPLES_NATIVE_DEVICE_HPP

#include <vkexec/detail/result.hpp>
#include <vkexec/queue_context.hpp>
#include <vulkan/vulkan_core.h>

#include <memory>

namespace vkexec::examples {

struct queue_ref
{
  VkQueue queue_{ VK_NULL_HANDLE };
  std::uint32_t family_{ VK_QUEUE_FAMILY_IGNORED };
};

struct device_options
{
  bool validation_layers_{ false };
  bool graphics_{ false };
  bool dynamic_rendering_{ false };
  bool buffer_device_address_{ false };
  bool additional_queue_{ false };
};

// Caller-side Vulkan setup shared by the headless examples and test fixtures.
class native_device
{
public:
  [[nodiscard]] static auto make(device_options const &options = {}) -> vkexec::detail::result<native_device>;
  ~native_device();
  native_device(native_device &&) noexcept;
  auto operator=(native_device &&) noexcept -> native_device &;
  native_device(native_device const &) = delete;
  auto operator=(native_device const &) -> native_device & = delete;

  [[nodiscard]] auto instance() const noexcept -> VkInstance;
  [[nodiscard]] auto physical_device() const noexcept -> VkPhysicalDevice;
  [[nodiscard]] auto device() const noexcept -> VkDevice;
  [[nodiscard]] auto queue() const noexcept -> queue_ref;
  [[nodiscard]] auto second_queue() const noexcept -> queue_ref;

private:
  struct state;
  explicit native_device(std::unique_ptr<state> impl) noexcept;
  std::unique_ptr<state> impl_;
};

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_NATIVE_DEVICE_HPP
