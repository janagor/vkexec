# stdexec API migration

Graph branching uses `vkexec::parallel(...)`. It accepts pass adaptor closures and describes branches within one Vulkan graph. Use `stdexec::when_all(...)` to combine independent senders; it does not fuse submissions.

| Previous spelling | Current API |
| --- | --- |
| `vkexec::when_all(...)` | `vkexec::parallel(...)` |
| `scheduler_options` | `context_options` |
| `make_dynamic_pass_graph(schedule(scheduler))` | `dynamic_graph_builder{scheduler}` followed by `std::move(builder).build()` |
| `dynamic_pass_graph_sender` | `dynamic_graph_sender` |
| `make_sender(callable)` | Internal `detail::defer_result(callable)`; use public resource factories in application code |
| Context completion-agent registration | Internal `detail::context_access`; ordinary execution uses senders |

These are source-breaking changes. Examples, benchmarks, and existing test sources use the new spellings.

## Dynamic graphs

```cpp
vkexec::dynamic_graph_builder builder{scheduler};
auto first = builder.add(vkexec::compute_pass(bind_a, vkexec::dispatch{}));
auto second = builder.add_after({first}, vkexec::compute_pass(bind_b, vkexec::dispatch{}));
auto sender = std::move(builder).build();
stdexec::sync_wait(std::move(sender));
```

The builder owns mutable CPU metadata and is not a sender. `append()`, `append_after()`, and `append_queue()` remain builder conveniences. `build()` consumes the builder and returns a move-only sender with no building methods. Construction and connection may allocate or copy CPU data. GPU recording and submission begin in `start()`.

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

Post-GPU callbacks may return `void` or `status`. Failure prevents subsequent success callbacks and is reported through the sender error channel, or through `recorded_graph::complete()` for external recording. Tensor staging invalidation uses this status path.

Tensor utility extraction and consolidation of compute convenience overloads remain separate module/API work. Pipeline factories accept precompiled SPIR-V; compile GLSL with an external shader compiler before creating a pipeline. Typed pass graphs, hazard tracking, allocation protocols, explicit submission interoperability, and optional Vulkan modules remain available.
