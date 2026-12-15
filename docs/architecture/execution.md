# Execution model implementation

```{graphviz} diagrams/lifecycle.dot
```

## `context`

`context` coordinates the Vulkan device and queues, command pool, submission synchronization, host agent, and completion agent. It owns its internal machinery. `factory::make_context()` creates an owned instance/device; `factory::adopt_context()` borrows an embedder's handles and queues. A context is an execution resource, not itself a stdexec scheduler.

## `scheduler`

`vkexec::scheduler` identifies a context and queue. `stdexec::schedule(ctx->get_scheduler())` selects the compute queue. When started on its own, the sender submits a fenced marker with zero command buffers. It delivers `set_value` on the context host agent after the GPU reaches that marker. An immediately attached recording chain folds the marker into its submission.

## Scheduler environments

`scheduler_env` advertises the vkexec domain and the context scheduler for `set_value`. This is a value-completion guarantee; error and stopped completions need not run on that scheduler. A domain-only environment can advertise vkexec lowering without claiming a completion scheduler. Recording requires a predecessor with a known Vulkan queue and a value completion on `vkexec::scheduler`.

## Semantic expression lowering

The Vulkan domain collects adjacent compatible callbacks into a recording submission. See [Domain lowering](domain-lowering.md) for how it handles queue selection and host continuations.

## Pass sequences

A pass sequence owns its ordered steps. `record(callback)` decays and stores its callable by value and invokes it as an lvalue with a recording `VkCommandBuffer`. `connect()` transfers or copies the steps into the operation state. Construction and connection can allocate host storage and do no Vulkan work. Captured Vulkan handles and explicit references remain caller-owned through completion.

## Submission and completion

On `start()`, a sequence containing `record` posts command-buffer recording and submission to the context host agent. The existing fence worker observes GPU progress and releases the command buffer. The operation then delivers value completion on the context host agent, after publishing any successful profiling samples.

`start() != wait for GPU`. `sync_wait(...)` is an explicit blocking boundary.

## Cancellation and completion channels

The receiver observes `set_value()` on success, `set_error(vkexec::error)` on Vulkan failure, and `set_stopped()` on cancellation. A throwing `record` callback discards the unfinished command buffer and delivers `set_error(std::exception_ptr)` in exception-enabled builds. A stop observed before submission can prevent work from being submitted. Submitted work retires before completion.
