# stdexec composition

Use `record(callback)` for native Vulkan commands and explicit barriers. Runtime-variable recordings can use ordinary C++ loops inside the callback. Independent operations compose with `stdexec::when_all`. Use `stdexec::let_value` to compose a new Vulkan sender from upstream values.

The existing `custom_pass` and compute wrappers remain available until the compute API migration in PR 3. Allocator and context changes are planned for PRs 4 and 5, and custom wait and external recording changes for PR 6.

## Drawing

Use `record` on a graphics-capable queue with application-owned Vulkan pipelines and attachments. Use native Vulkan acquisition and presentation for windowed rendering. See the [presentation guide](../guides/presentation.md) for a working example and the planned WSI sender boundary.

## Blocking consumption and readback

Prefer `stdexec::sync_wait` for standard blocking consumption. Use `vkexec::wait_outcome` to inspect typed errors and stopped completion, particularly without exceptions. Existing `try_sync_wait`, value unwrapping helpers, and `vkexec::sync_wait` remain available with their existing contracts. The standard consumer throws the original `vkexec::error`; the vkexec throwing consumer converts it to `std::system_error`.

Post-GPU callbacks may return `void` or `status`. Failure prevents subsequent success callbacks and is reported through the sender error channel, or through `recorded_sequence::complete()` for external recording.

Pipeline factories accept precompiled SPIR-V; compile GLSL with an external shader compiler before creating a pipeline. Typed pass sequences, allocation protocols, explicit submission interoperability, and optional Vulkan modules remain available.
