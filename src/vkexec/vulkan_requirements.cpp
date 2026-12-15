#include <vkexec/vulkan_requirements.hpp>

#include <vulkan/vulkan_core.h>

#include <span>

namespace vkexec::vulkan_library {

auto required_instance_extensions() noexcept -> std::span<char const *const> { return {}; }

auto required_device_extensions() noexcept -> std::span<char const *const> { return {}; }

auto required_features() noexcept -> VkPhysicalDeviceFeatures
{
  // No core feature bits required yet; extension features are requested via vulkan_requirements.
  return {};
}

}// namespace vkexec::vulkan_library
