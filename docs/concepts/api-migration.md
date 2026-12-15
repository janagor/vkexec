# stdexec composition

Use `record(callback)` for native Vulkan commands and explicit barriers. Runtime-variable recordings can use ordinary C++ loops inside the callback. Independent operations compose with `stdexec::when_all`. Use `stdexec::let_value` to compose a new Vulkan sender from upstream values.

Replace `custom_pass` and specialized compute adaptors with `record`. Prepare pipelines, layouts, and descriptors with Vulkan and capture the handles they supply. Replace the removed barrier recipes with Vulkan pipeline barriers that match the application's accesses.

Move resource allocation into application code and pass Vulkan handles to recordings. The old VMA target and allocator concept have been removed from the installed package. The [custom allocator example](../guides/custom-allocator.md) shows how to use VMA with `record`.

Replace `factory::make_context` and `factory::adopt_context` with application-owned Vulkan setup and `queue_context`. Replace `on_queue` with scheduling on the context for the desired queue. Keep each queue context alive through its schedulers, senders, and operations. Custom wait and external recording changes are planned for PR 6.

## Drawing

Use `record` on a graphics-capable queue with application-owned Vulkan pipelines and attachments. Use native Vulkan acquisition and presentation for windowed rendering. See the [presentation guide](../guides/presentation.md) for a working example and the planned WSI sender boundary.

## Blocking consumption and readback

Prefer `stdexec::sync_wait` for standard blocking consumption. Use `vkexec::wait_outcome` to inspect typed errors and stopped completion, particularly without exceptions. Existing `try_sync_wait`, value unwrapping helpers, and `vkexec::sync_wait` remain available with their existing contracts. The standard consumer throws the original `vkexec::error`; the vkexec throwing consumer converts it to `std::system_error`.
