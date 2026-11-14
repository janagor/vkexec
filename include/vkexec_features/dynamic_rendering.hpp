#ifndef VKEXEC_FEATURES_DYNAMIC_RENDERING_HPP
#define VKEXEC_FEATURES_DYNAMIC_RENDERING_HPP

#include <vkexec_features/feature.hpp>

namespace vkexec::feat {

/**
 * Feature tag for dynamic rendering (core 1.3 / `VK_KHR_dynamic_rendering`).
 *
 * Enables the device feature. Vulkan 1.3 records `vkCmdBeginRendering` and
 * `vkCmdEndRendering`. Vulkan 1.2 with `VK_KHR_dynamic_rendering` records
 * `vkCmdBeginRenderingKHR` and `vkCmdEndRenderingKHR`, loaded with
 * `vkGetDeviceProcAddr`. Pipelines use `VkPipelineRenderingCreateInfo`.
 *
 * @see feature_traits, configure, available
 */
struct dynamic_rendering
{
};

template<> struct feature_traits<dynamic_rendering>
{
  [[nodiscard]] static constexpr auto name() -> std::string_view { return "dynamic_rendering"; }
  [[nodiscard]] static auto available(context const &ctx) -> bool;
  static auto configure(vulkan_requirements &req) -> void;
};

}// namespace vkexec::feat

#endif// VKEXEC_FEATURES_DYNAMIC_RENDERING_HPP
