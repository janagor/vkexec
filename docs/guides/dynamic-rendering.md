# Dynamic rendering

Enable `dynamicRendering` when creating the Vulkan device. On Vulkan 1.3, use `VkPhysicalDeviceVulkan13Features` or `VkPhysicalDeviceDynamicRenderingFeatures` in the device feature chain. On Vulkan 1.2, enable `VK_KHR_dynamic_rendering`, enable the corresponding feature, and resolve `vkCmdBeginRenderingKHR` and `vkCmdEndRenderingKHR` with `vkGetDeviceProcAddr`.

Create a `queue_context` with the configured Vulkan device and a queue from a family with `VK_QUEUE_GRAPHICS_BIT`. Fill the attachment layouts, load/store operations, and render area in `VkRenderingInfo`. Record the explicit image transitions and rendering commands in `vkexec::record`. For draws, create the graphics pipeline with a null render pass and a `VkPipelineRenderingCreateInfo` that describes the attachment formats.

The dynamic rendering example uses the core commands to clear a swapchain image. The callback transitions it into color-attachment layout before rendering and into present layout afterward.

```{literalinclude} ../../examples/extensions/dynamic_rendering/dynamic_rendering.cpp
:language: cpp
:start-at: auto record_swapchain_clear
:end-before: auto run()
```
