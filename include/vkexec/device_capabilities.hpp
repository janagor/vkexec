#ifndef VKEXEC_DEVICE_CAPABILITIES_HPP
#define VKEXEC_DEVICE_CAPABILITIES_HPP

#include <vulkan/vulkan_core.h>

#include <cstdint>

namespace vkexec {

//! Features enabled and usable on this logical device.
struct device_capabilities
{
  std::uint32_t api_version_{ VK_API_VERSION_1_0 };
  bool synchronization2_{ false };
  bool timeline_semaphore_{ false };
  bool buffer_device_address_{ false };
  bool dynamic_rendering_{ false };
  bool shader_demote_to_helper_invocation_{ false };
  bool shader_untyped_pointers_{ false };
};

}// namespace vkexec

#endif// VKEXEC_DEVICE_CAPABILITIES_HPP
