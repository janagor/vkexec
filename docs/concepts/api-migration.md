# stdexec composition

Use `record(callback)` for native Vulkan commands and explicit barriers. Runtime-variable recordings can use ordinary C++ loops inside the callback. Independent operations compose with `stdexec::when_all`. Use `stdexec::let_value` to compose a new Vulkan sender from upstream values.

Replace `custom_pass` and specialized compute adaptors with `record`. Prepare pipelines, layouts, and descriptors with Vulkan and capture the handles they supply. Replace the removed barrier recipes with Vulkan pipeline barriers that match the application's accesses.

Move resource allocation into application code and pass Vulkan handles to recordings. The old VMA target and allocator concept have been removed from the installed package. The [custom allocator example](../guides/custom-allocator.md) shows how to use VMA with `record`.

Replace `factory::make_context` and `factory::adopt_context` with application-owned Vulkan setup and `queue_context`. Replace `on_queue` with scheduling on the context for the desired queue. Keep each queue context alive through its schedulers, senders, and operations.

## Drawing

Use `record` on a graphics-capable queue with application-owned Vulkan pipelines and attachments. Use native Vulkan acquisition and presentation for windowed rendering. See the [presentation guide](../guides/presentation.md) for a working example and the planned WSI sender boundary.

## Blocking consumption and readback

Consume work with `stdexec::sync_wait` and extract values from the engaged tuple. Recover typed errors and stops with `stdexec::upon_error` and `stdexec::upon_stopped`, including for builds without exceptions.

For caller-owned command buffers, invoke the native recording function directly. The application manages the buffer and its submission. Use `record` when vkexec should own that lifecycle.
