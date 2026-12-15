# Error and cancellation implementation

`vkexec::error` carries a standard error code and optional call context. Vulkan failures preserve the exact negative `VkResult` using the linked library's `vulkan_category()`. Host failures represented as codes use `std::errc`. Synchronous operations such as legacy queue submission and profiling setup use `result<T>` or `status` with that same error value.

In exception-enabled builds, the scheduler and recording sender also advertise `std::exception_ptr`. Their non-throwing operation entry points catch host exceptions and deliver the original pointer. The fence worker can propagate individual Vulkan error codes or one host exception to affected jobs without allocating. The no-exceptions signatures omit the exception channel.

Failures before submission release any command-buffer lease immediately. A submit that reports device loss can leave resources in use. The runtime waits for retirement before releasing them and then reports the original error. A polling failure after submission likewise keeps the fence and command-buffer lease alive until the real wait confirms retirement or device loss. Cancellation is a separate completion channel and submitted work retires before it can complete.

The caller supplies valid Vulkan handles, commands, and synchronization as described in the [queue context contract](../concepts/contexts-and-schedulers.md). Vulkan validation diagnostics are outside the sender's error contract. See [Errors](../concepts/errors.md) for standard blocking and recovery behavior.
