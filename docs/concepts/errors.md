# Errors

Vulkan execution failures complete with `set_error(vkexec::error)`. The error's `code_` holds the exact negative `VkResult` in `vkexec::vulkan_category()`. Other reported failures, such as a profiler bound to the wrong device, can use standard host error codes. Use `message()` for diagnostic text. A thrown recording callback or host exception completes with `set_error(std::exception_ptr)` in exception-enabled builds. Cancellation completes with `set_stopped()`.

With exceptions enabled, `stdexec::sync_wait` throws the original `vkexec::error` or rethrows the exception stored in the pointer. The pinned stdexec terminates on an unhandled error in a no-exceptions build. Compose `stdexec::upon_error` to handle the typed errors before waiting in either build mode. Use `stdexec::upon_stopped` to recover cancellation or inspect the empty optional returned by `stdexec::sync_wait`.

Keep Vulkan handles valid and supply legal recording commands and synchronization. Validation-layer messages remain separate diagnostics. Read GPU output after successful completion and the required memory-visibility steps.
