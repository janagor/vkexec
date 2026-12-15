# Execution model

vkexec is a stdexec sender domain for Vulkan work. Scheduling on a context gives the pipeline its execution environment; pass adaptors add semantic GPU operations. The resulting sender is a description of work, not a recorded command buffer.

```text
CPU scheduler -> semantic sender pipeline -> Vulkan queue
    -> GPU execution -> completion agent -> context host scheduler
    -> downstream receiver
```

## From description to submission

Composing `stdexec::schedule(ctx->get_scheduler()) | vkexec::record(callback)` stores the callable by value. Construction and connection can allocate host storage. On start, the host agent records and submits one command buffer for each compatible chain of adjacent recordings. The caller keeps borrowed Vulkan handles and references valid through completion.

## GPU completion and host continuation

The completion agent observes the submission fence. Once GPU work finishes, value completion moves to the context host agent. A `stdexec::then` continuation runs on the host after the preceding submission retires. Recordings after such a continuation use a new submission on the known queue. When the predecessor can switch queues, use `stdexec::let_value` to build a fresh chain starting at the intended Vulkan scheduler, or explicitly transfer to that scheduler with `stdexec::continues_on`. Within a batch, applications record explicit Vulkan barriers to order GPU accesses.

Use `stdexec::sync_wait` when the current thread must see results before continuing. Use `vkexec::wait_outcome` for explicit typed error and stop inspection, including builds without exceptions, or connect the sender to a receiver for asynchronous completion. [The first program](../getting-started/first-program.md) demonstrates the blocking boundary. [Execution architecture](../architecture/execution.md) describes the implementation path.

## Graphics and presentation

Record graphics work on a graphics-capable queue with the same `record` adaptor. Keep the connected operation state and borrowed images, pipelines, descriptors, and other Vulkan objects alive through terminal completion. For windowed rendering, the application acquires an image and presents it with Vulkan WSI after arranging the necessary dependencies. See [Presentation](../guides/presentation.md).

## Completion worker and runtime lifetime

The completion worker keeps pending/active registrations in lists, transfers nodes
with `splice`, and polls a bounded stack array of fences. These worker operations
perform no host allocation after registration. A defensive worker allocation-fault
fallback uses the existing retirement cleanup before error delivery; it never
releases a submitted loan merely because polling failed. Receiver continuations
and Vulkan driver internals remain outside this host-allocation guarantee.

A terminal callback may release its operation state and the last context owners on a runtime worker. Contexts use a custom runtime deleter:
final release on either runtime worker transfers the still-live runtime to the
process-wide retirement executor without allocating. That executor joins the
workers after the completion callback returns, then destroys Vulkan resources.
The internal retirement future is fulfilled after those joins and resource destruction.
