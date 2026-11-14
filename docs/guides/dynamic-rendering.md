# Dynamic rendering

`vkexec::feat::dynamic_rendering` enables the device feature. Callers record the commands, and the entry points follow the negotiated API version.

Vulkan 1.3 provides `vkCmdBeginRendering` and `vkCmdEndRendering`. Vulkan 1.2 with `VK_KHR_dynamic_rendering` provides `vkCmdBeginRenderingKHR` and `vkCmdEndRenderingKHR`. Load those KHR commands with `vkGetDeviceProcAddr`:

```cpp
auto begin_rendering =
  vkexec::resolve_device_proc<PFN_vkCmdBeginRenderingKHR>(ctx.device(), "vkCmdBeginRenderingKHR");
auto end_rendering =
  vkexec::resolve_device_proc<PFN_vkCmdEndRenderingKHR>(ctx.device(), "vkCmdEndRenderingKHR");
```

Request Vulkan 1.3 to record the core commands. `configure_vulkan_13` includes the same feature:

```cpp
requirements.api_version_major_ = 1;
requirements.api_version_minor_ = 3;
vkexec::feat::configure<vkexec::feat::dynamic_rendering>(requirements);
```

With an API version below 1.3, `configure<dynamic_rendering>` requests `VK_KHR_dynamic_rendering` and the caller records the KHR commands.

Record on a graphics queue. The scheduler defaults to the compute queue. Dynamic rendering requires `VK_QUEUE_GRAPHICS_BIT`. Transition the color image to `VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL` before rendering:

```cpp
auto work = stdexec::schedule(ctx.get_scheduler())
  | vkexec::on_queue(ctx.graphics_queue_ref())
  | vkexec::barrier::image({
      .image_ = color_image,
      .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
      .new_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .dst_stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dst_access_ = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    })
  | vkexec::custom_pass([&](VkCommandBuffer cmd) {
      vkCmdBeginRendering(cmd, &rendering_info);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(cmd, vertex_count, 1, 0, 0);
      vkCmdEndRendering(cmd);
    });
```

`rendering_info` is a `VkRenderingInfo` the caller fills. The commands in this sequence are the Vulkan 1.3 entry points, so the context API version is 1.3 or newer. On Vulkan 1.2, call the resolved KHR function pointers with the same `VkRenderingInfo`. Graphics pipelines are created with `VkPipelineRenderingCreateInfo` and a null render pass. Descriptor-heap graphics pipelines take color and depth formats through `heap_graphics_layout_desc` and fill that structure.

The [compiled example](https://github.com/janagor/vkexec/blob/main/examples/extensions/dynamic_rendering/dynamic_rendering.cpp) requests Vulkan 1.3, records into the presenter's graphics command buffer, and clears a swapchain image with `vkCmdBeginRendering`.
