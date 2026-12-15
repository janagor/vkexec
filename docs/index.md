# vkexec documentation

vkexec composes Vulkan work with stdexec senders. A scheduler supplies the Vulkan queue and `record` supplies the commands.

```cpp
vkexec::queue_context ctx{device, queue, queue_family_index};
auto work = stdexec::schedule(ctx.get_scheduler())
  | vkexec::record(record_commands);
auto completion = stdexec::sync_wait(std::move(work));
```

The [compiled compute program](https://github.com/janagor/vkexec/blob/main/examples/compute_execution.cpp) supplies the context, pipeline, bindings, and result check behind this expression. `sync_wait` is the explicit host boundary; a connected receiver can instead observe completion asynchronously.

vkexec provides:

- **stdexec-native composition:** senders and receivers carry success, error, and stopped completions.
- **Native recording:** adjacent compatible callbacks share a command buffer and a submission.
- **Asynchronous GPU execution:** `start()` queues recording and submission. Value completion follows GPU retirement.

Start with [Getting Started](getting-started/index.md) for a compiled tutorial. Use the [API Reference](api/index.md) for public declarations and [Architecture](architecture/index.md) for implementation design. The [Concepts](concepts/index.md), [Guides](guides/index.md), [Examples](examples/index.md), and [Development](development/index.md) sections cover the next steps.

```{toctree}
:maxdepth: 2

getting-started/index
concepts/index
guides/index
record_into
examples/index
api/index
architecture/index
development/index
```
