# Ordered GPU pass sequences

vkexec fuses a typed pass chain into one command buffer on one selected queue and submits it once. Passes and explicit barriers record in declared order.

```cpp
auto work = stdexec::schedule(ctx.get_scheduler())
  | vkexec::compute_pass(first_bind, first_dispatch)
  | vkexec::barrier::compute_to_compute()
  | vkexec::compute_pass(second_bind, second_dispatch);
stdexec::sync_wait(std::move(work));
```

Select a queue with `on_queue(queue)` before the first pass. Queue selection within a sequence is a compile-time error. The default is the context compute queue.

The developer supplies all memory dependencies, image layout transitions, and queue-family ownership transfers. Resource bindings supply descriptor data; they do not establish synchronization. vkexec does not infer resource hazards or insert barriers.

For runtime-variable commands use `custom_pass(callback)`. Its callback receives a recording `VkCommandBuffer`, returns `void` or `status`, and can contain ordinary C++ loops and Vulkan calls.

Construction and connection may allocate CPU data but perform no Vulkan execution. `start()` checks cancellation, records commands, and submits once. Successful completion follows GPU fence retirement and successful `after_gpu` callbacks. Cancellation after submission waits for retirement before cleanup and stopped completion. Errors also retain submitted resources until retirement.

Use `stdexec::when_all` to join independent GPU senders. It joins host-observed completions and does not create Vulkan semaphore dependencies or memory barriers. `stdexec::let_value` can start dependent work after a preceding sender retires; this adds a host completion boundary. For GPU concurrency or efficient dependent submissions, use `context::submit(queue_submit)` with explicit binary or timeline semaphore waits and signals, barriers, and ownership transfers.

`present()` attaches acquire waiting, render-finished signaling, and a borrowed presenter fence to the single graphics-queue submission. Render passes or explicit barriers must establish `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`; the acquire wait covers color-attachment output, so earlier swapchain-image accesses require suitable explicit acquisition synchronization.

For caller-owned command buffers see [external recording](../record_into.md).
