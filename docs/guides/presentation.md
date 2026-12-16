# Presentation

Applications own the window, surface, swapchain, image views, and presentation policy. The examples create these resources with GLFW and Vulkan 1.3 and create a `queue_context` for each queue they use with vkexec. For native presentation on one of those queues, the examples hold its `lock_queue()` guard during `vkQueuePresentKHR`.

The triangle example waits for the image-acquisition fence, records on the graphics queue, and waits for GPU completion before calling `vkQueuePresentKHR`. It keeps each image in `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR` when handing it to Vulkan for presentation. The example continues using a suboptimal swapchain. On resize or out-of-date status, it waits for rendering to retire before recreating the swapchain. It keeps older swapchains and their present semaphores alive until it reacquires the replacement’s first presented image and waits on the acquisition fence.

```{literalinclude} ../../examples/triangle.cpp
:language: cpp
:start-at: while (!win.should_close()) {
:end-at: win.wait_idle();
```

The async compute example uses `record(commands, options)` to signal a binary semaphore in its single-queue path. Its split-queue path uses explicit Vulkan submissions under the corresponding queue locks. Presentation waits on the semaphore assigned to that swapchain image. The example reuses the semaphore only after reacquiring the image and waiting for acquisition. A presentation call returning successfully does not establish that the presentation engine has finished using the image or its semaphore.

At shutdown the example uses the legacy device-idle fallback for the remaining swapchains and present semaphores. Presentation can outlive device idle, so this fallback is best effort. Applications that need that guarantee at shutdown can use present fences from swapchain maintenance1. See [Swapchain Recreation](https://docs.vulkan.org/samples/latest/samples/api/swapchain_recreation/README.html#_swapchain_recreation).

## Planned WSI senders

PR 8 will add asynchronous image acquisition and presentation over caller-owned Vulkan handles. They will carry an image index on successful acquisition, propagate Vulkan status including suboptimal or out-of-date results, and allow explicit binary semaphore handoff. Applications will continue to select queues, create and recreate swapchains, and manage frame and resource lifetimes.
