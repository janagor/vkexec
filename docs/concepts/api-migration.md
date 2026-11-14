# stdexec composition

Use ordered typed pass sequences with explicit barriers. Runtime-variable work belongs in `custom_pass(callback)` using ordinary C++ loops. Independent operations compose with `stdexec::when_all`; dependent host sequencing uses `stdexec::let_value`.

## Drawing

All draw variants use semantic sender expressions lowered by `vkexec::domain`:

```cpp
auto frame = stdexec::just()
           | stdexec::continues_on(scheduler)
           | vkexec::draw(presenter, pipeline, 3);
```

The predecessor must advertise value completion on a `vkexec::scheduler`. Its error and stop completions propagate without acquiring a frame. Successful completion starts acquisition, recording, submission, and presentation. The draw completes after GPU retirement, as before; this does not promise display visibility.

## Blocking consumption and readback

Prefer `stdexec::sync_wait` for standard blocking consumption. Use `vkexec::wait_outcome` to inspect typed errors and stopped completion, particularly without exceptions. Existing `try_sync_wait`, value unwrapping helpers, and `vkexec::sync_wait` remain available with their existing contracts. The standard consumer throws the original `vkexec::error`; the vkexec throwing consumer converts it to `std::system_error`.

Post-GPU callbacks may return `void` or `status`. Failure prevents subsequent success callbacks and is reported through the sender error channel, or through `recorded_sequence::complete()` for external recording.

Pipeline factories accept precompiled SPIR-V; compile GLSL with an external shader compiler before creating a pipeline. Typed pass sequences, allocation protocols, explicit submission interoperability, and optional Vulkan modules remain available.
