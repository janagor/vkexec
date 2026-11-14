# Graphics

Graphics pipelines and presentation interfaces.

`record_draw` requires an active compatible render pass and leaves it open.
`record_draw_pass` and `graphics_pipeline::record_pass` begin and end a render pass;
the command buffer remains recording. The owner that began command-buffer
recording ends it: `presenter::end_frame` does this for normal frames, while
`presenter::finish_frame_recording` does it before caller-managed submission.

`graphics_pass(target, bind, draw)` adds a draw to a pass sequence. The target names
the render pass, framebuffer, and render extent.
The developer supplies all barriers and image transitions required before and after the draw. The Vulkan render pass defines its attachment initial and final layouts. A presented swapchain image must finish in `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`. Descriptor resource tables serve descriptor creation; they do not infer synchronization or require access metadata to execute a draw.

## Public headers

- [`<vkexec_graphics/graphics_pipeline_resources.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec_graphics/graphics_pipeline_resources.hpp)
- [`<vkexec_graphics/pass.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec_graphics/pass.hpp)
- [`<vkexec_graphics/presenter.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec_graphics/presenter.hpp)

## Representative declarations

```{doxygenstruct} vkexec::handles::graphics_pipeline
:project: vkexec
:outline:
```

```{doxygenclass} vkexec::owned::graphics_pipeline
:project: vkexec
:outline:
```

```{doxygenclass} vkexec::owned::presenter
:project: vkexec
:outline:
```
