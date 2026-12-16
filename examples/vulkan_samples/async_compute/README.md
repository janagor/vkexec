# Async Compute

This adapts the [Khronos Async Compute workload](https://github.com/KhronosGroup/Vulkan-Samples/tree/main/samples/performance/async_compute) to vkexec. It loads Bonza, renders a directional shadow map, renders the scene to an RGBA16F HDR target, runs threshold and blur passes, and composites HDR and bloom to the swapchain.

## Run

Build `vkexec_vs_async_compute` with examples enabled and run either:

```sh
vkexec_vs_async_compute --queues=single
vkexec_vs_async_compute --queues=async
```

The default is `--queues=async`. Async mode uses a separate queue context for the dedicated compute queue when its family differs from graphics, and otherwise falls back to the graphics queue. Single mode always records the frame on the graphics queue. The program prints the selected families.

WASD and Q/E move the camera. Hold the right mouse button to look around. Async mode permits two frame-resource sets in flight.

## Frame dependencies

Single mode uses `vkexec::record` for shadow rendering, HDR rendering, bloom compute, and composition in one graphics submission. It waits for the submission to retire before presenting.

Async mode submits three command buffers:

```text
graphics: shadow depth -> forward RGBA16F HDR -> signal graphics_done
compute:  wait graphics_done -> threshold -> downsample -> blur up -> signal compute_done
graphics: wait compute_done -> HDR/bloom composite -> signal this image's render_finished
presentation: wait render_finished -> present
```

The window waits for the Vulkan acquisition fence before recording. The single-queue mode signals its presentation semaphore through `vkexec::record` submission options. The split-queue mode waits and signals its binary semaphores with `vkQueueSubmit2` under the context queue locks. The example uses one final signal semaphore per swapchain image and reuses it only after waiting for reacquisition of that image. When the graphics and compute families differ, the HDR image and the final bloom image use paired release and acquire image barriers. Transfer barriers are omitted when both submissions use the same family. The shadow image stays on the graphics family. Compute passes use sampled inputs, storage outputs, and an image barrier between dependent passes.

The shadow map is 4096² and HDR is twice the swapchain resolution. See [third-party notices](../THIRD_PARTY.md) for the Bonza scene and shaders.
