# Execution model implementation

```{graphviz} diagrams/lifecycle.dot
```

## `queue_context`

`queue_context` borrows a Vulkan device and one queue. It owns command pools for that queue family, the submission lock, the completion timeline, and the host and completion workers. The caller creates and configures the Vulkan objects.

## `scheduler`

`vkexec::scheduler` identifies a queue context. `stdexec::schedule(ctx.get_scheduler())` selects its queue. When started on its own, the sender signals its completion timeline in a submission with zero command buffers. It delivers `set_value` on the context host agent after the GPU reaches that marker. An immediately attached recording chain folds the marker into its submission.

## Scheduler environments

`scheduler_env` advertises the vkexec domain and the context scheduler for `set_value`. This is a value-completion guarantee. Error and stopped completions can run on the calling thread or a runtime worker. Recording requires a predecessor with a known Vulkan queue and a value completion on `vkexec::scheduler`.

## Semantic expression lowering

The Vulkan domain collects adjacent compatible callbacks into a recording submission. See [Domain lowering](domain-lowering.md) for how it handles queue selection and host continuations.

## Pass sequences

A pass sequence owns its ordered steps. `record(callback)` decays and stores its callable by value and invokes it as an lvalue with a recording `VkCommandBuffer`. `connect()` transfers or copies the steps into the operation state. Construction and connection can allocate host storage and do no Vulkan work. Captured Vulkan handles and explicit references remain caller-owned through completion.

## Submission and completion

On `start()`, a sequence containing `record` posts command-buffer recording and submission to the context host agent. Both standalone scheduling and recordings prepare the retirement bookkeeping before committing a submission. The host agent assigns timeline values under the queue lock in submission order and publishes pending jobs without allocating. The completion worker waits for the recorded timeline values. A recording returns its command-buffer lease before notifying the receiver. Successful completion runs on the context host agent after any profiling results are published. Use `stdexec::sync_wait` at a blocking boundary.

## Cancellation and completion channels

The receiver observes `set_value()` on success, `set_error(vkexec::error)` on Vulkan failure, and `set_stopped()` on cancellation. In exception-enabled builds, a throwing callback discards the unfinished command buffer and reports the exception through `set_error(std::exception_ptr)`. See [Cancellation](../concepts/cancellation.md) for the submission and terminal decisions.
