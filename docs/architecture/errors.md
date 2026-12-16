# Error and cancellation implementation

`vkexec::error` carries a standard error code and optional call context. Vulkan failures preserve the exact negative `VkResult` using the linked library's `vulkan_category()`. Host failures represented as codes use `std::errc`. Synchronous profiling setup uses the same error value. The queue context constructor can throw it if Vulkan cannot create the completion semaphore.

In exception-enabled builds, the scheduler and recording sender also advertise `std::exception_ptr`. Their non-throwing operation entry points catch host exceptions and deliver the original pointer. The completion worker can deliver Vulkan error codes without allocating. The no-exceptions signatures omit the exception channel.

A recording or preparation failure releases its command-buffer lease without submitting. A non-loss submit failure leaves the internal signal value available for the next submission. Submit-time device loss can leave resources in use, so the affected operation retains its lease until a Vulkan wait confirms retirement or returns device loss. A completion wait error triggers a fallback wait before resource release. Repeated wait failures that prevent the runtime from establishing either retirement or loss terminate the process. A context that observes device loss fails affected work, rejects new submissions, and stops recycling command pools.

The caller supplies valid Vulkan handles, commands, and synchronization as described in the [queue context contract](../concepts/contexts-and-schedulers.md). Vulkan validation diagnostics are outside the sender's error contract. See [Errors](../concepts/errors.md) for standard blocking and recovery behavior.
