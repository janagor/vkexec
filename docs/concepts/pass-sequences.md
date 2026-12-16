# Ordered GPU recordings

Adjacent compatible `vkexec::record` callbacks run in order in one command buffer and one submission. Select the queue by scheduling on its queue context.

```cpp
auto work = stdexec::schedule(ctx.get_scheduler())
  | vkexec::record(producer)
  | vkexec::record(dependency)
  | vkexec::record(consumer);
stdexec::sync_wait(std::move(work));
```

Each callable accepts a recording `VkCommandBuffer` and returns `void`. The middle callable can issue a Vulkan pipeline barrier with the stages and access masks required by the producer and consumer. Application code supplies memory dependencies, image layout transitions, and queue-family ownership transfers. See the [multi-pass example](../examples/multi-pass.md).

Construction and connection may allocate host storage. On start, the context host agent records and submits the work. Success follows GPU retirement. Cancellation after submission also waits for retirement.

Use `stdexec::when_all` to join independent GPU senders and `stdexec::let_value` to start new dependent work after a preceding sender retires. For GPU dependencies between submissions, configure [binary or timeline semaphore waits and signals](../architecture/synchronization.md) on the first `record` of each batch.

For a caller-owned command buffer, invoke the native recording callable directly while the buffer is recording. The application owns submission and retirement in that path.
