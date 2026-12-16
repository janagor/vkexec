# Presentation

Applications own the window, surface, swapchain, image views, and presentation policy. Enable `VK_KHR_swapchain` on a Vulkan 1.3 device and choose queues that support the required work and presentation to the surface. Create one `queue_context` per queue used with vkexec. If graphics and presentation use the same queue, share its context.

## Optional WSI senders

Build with `-Dvkexec_BUILD_WSI=ON` to use `<vkexec_wsi/wsi.hpp>` and link `vkexec::wsi`. Installed consumers can require the `wsi` component in `find_package(vkexec CONFIG REQUIRED COMPONENTS wsi)`. Window and device setup come from the application.

Both senders invoke Vulkan on the queue context's host worker. Creation and connection are lazy. Presentation uses the same queue lock as core submissions. Hold `lock_queue()` during any direct queue operations on a managed queue, and release it before waiting for a sender. The application serializes conflicting host access to each swapchain and synchronization object.

- `acquire_next_image(scheduler, swapchain, image_available)` returns a `wsi::acquired_image` containing the index and `VK_SUCCESS` or `VK_SUBOPTIMAL_KHR`. Use a valid unsignaled binary semaphore with no operations pending. The semaphore can still be unsignaled when the sender returns the index, so the rendering submission must wait on it before using the image. Keep the number of outstanding images within Vulkan's acquisition limits.
- Each acquire attempt uses timeout zero. `VK_NOT_READY` and `VK_TIMEOUT` schedule a new attempt on the same host worker at least 1 ms later, leaving the worker available for other tasks in the meantime. Stop is sampled before each attempt. A successful attempt still returns the acquired image if stop races with that call. Finish all operations before destroying the context. Shutdown wakes the worker if it is waiting on a timer.
- `present(scheduler, swapchain, image_index, waits)` copies the wait handles when building the sender. Each wait uses a binary semaphore whose signal and dependent signals have already been submitted. The present queue must have access to the image and the image must be in `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`. A started present sender ignores stop requests so the application can fulfill its acquired-image obligation.
- Presentation reports `VK_SUCCESS` or `VK_SUBOPTIMAL_KHR` when `vkQueuePresentKHR` returns. Display and presentation-engine completion happen separately. Keep the image, swapchain and wait semaphores alive until their Vulkan uses have finished.
- Terminal failures use `vkexec::error` with the exact `VkResult`. The caller decides when to recreate an out-of-date swapchain, recover a lost surface, or handle device loss. Acquire success commits an image obligation even when a later recording or presentation fails. Follow Vulkan's result-specific ownership and wait rules after a present error. [Vulkan presentation reference](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueuePresentKHR.html)

## Example frame

With `vkexec_BUILD_EXAMPLES=ON` and `vkexec_BUILD_WSI=ON`, build and run `vkexec_wsi_frame`. Pass `--frames=10` to render ten frames and exit with validation enabled.

```{literalinclude} ../../examples/wsi_frame.cpp
:language: cpp
:start-at: auto frame_work(
:end-before: auto draw(
```

The example records a dynamic-rendering clear and explicit image layout transitions. It waits on acquisition and signals a per-image render-finished semaphore using conservative `ALL_COMMANDS` stages. When graphics and present families differ, the example swapchain uses concurrent sharing. This example starts present after the render submission has retired, so it waits longer before enqueueing presentation than an application that presents as soon as the render signal is submitted. The serialized example trades throughput for a simpler frame flow and a GPU-retirement boundary before starting present.

The frame records the acquired index and status immediately. `sync_wait` supplies an unstoppable token. Out-of-date results request recreation, and suboptimal images remain usable. For a terminal render or present error the example exits. If render failed before consuming the acquisition semaphore, the example drains the acquisition signal with a native wait submission before teardown. Its own timeline signal allows it to distinguish that case from a submission that already retired.

The example reuses the acquisition semaphore after the rendering wait retires. It reuses each image's render-finished semaphore only after reacquiring that image and establishing acquisition completion. On resize it keeps retired swapchains and their present semaphores alive until reacquiring the new swapchain's first presented image and waiting for that acquisition.

At shutdown the examples use the legacy device-idle fallback for the remaining swapchains and present semaphores. Presentation can outlive device idle, so this fallback is best effort. Applications that need a presentation retirement guarantee at shutdown can use present fences from swapchain maintenance1. [Khronos swapchain recreation example](https://docs.vulkan.org/samples/latest/samples/api/swapchain_recreation/README.html#_swapchain_recreation)

## Direct Vulkan presentation

The triangle and async compute examples also demonstrate native presentation under the context's queue lock. The triangle example uses an acquisition fence. Async compute uses explicit binary semaphore handoff. Its split-queue path submits native work under the corresponding queue locks.
