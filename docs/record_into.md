# Recording a graph into a caller command buffer

Include `<vkexec/record_into.hpp>` and pass an already recording **primary**
command buffer, a graph, and a queue belonging to the context:

```cpp
auto graph = stdexec::schedule(ctx.get_scheduler())
  | vkexec::compute_pass(producer_bind, producer_params, dispatch)
  | vkexec::barrier::compute_to_compute()
  | vkexec::compute_pass(consumer_bind, consumer_params, dispatch);
auto recorded = vkexec::record_into(ctx, cmd, std::move(graph),
  { .queue_ = ctx.compute_queue_ref() });
if (!recorded) {
  // A recording failure can leave partial commands. Discard/reset cmd;
  // do not end and submit it or continue recording usable work into it.
  return vkexec::fail(recorded);
}
// Additional caller commands may follow, with caller-supplied dependencies.
vkEndCommandBuffer(cmd);
// Submit cmd using the caller's submission mechanism.
// After successful submission (including synchronous submit-and-wait):
auto marked = recorded->mark_submitted();
if (!marked) return vkexec::fail(marked);
// Keep recorded alive until completion has been established by the caller.
// After the caller's fence/completion mechanism confirms completion:
auto retired = recorded->complete();
```

Typed expressions and materialized typed sequences are supported. Copyable lvalues are copied; rvalues transfer their steps. The scheduled root must belong to `ctx`; arbitrary host senders are outside this synchronous API.

`record_into` records steps directly in order. It never allocates, begins, ends, resets, or submits command buffers, allocates submission synchronization, or waits for completion. Passes may allocate temporary descriptors or profiling queries. The returned `recorded_sequence` retains these resources and the steps.

The selected queue must match the supplied queue by handle and family. Attached presentation is rejected. The caller ensures that the command buffer family and recording state permit every command. All synchronization and image layout transitions are explicit, including entry and exit dependencies. Keep borrowed resources and pipelines alive through retirement.

After successful submission, call `mark_submitted()` before any retirement.
This transition is required even if a synchronous submit-and-wait has already
returned. Call `complete()` only after confirmed GPU completion. Callbacks run synchronously
on the calling thread. It runs `after_gpu()` and
then `commit_after_gpu()`, once, before freeing temporary descriptors and steps.
If a callback throws, the object is retired, cleanup runs, and `complete()`
returns an error; callbacks are not retried. If recording succeeds but the work
will never be submitted, first discard/reset the command buffer, then call
`abandon()`. Abandon frees recording resources without successful-completion
callbacks. `complete()` rejects a recording that has not been marked submitted;
`abandon()` rejects a submitted recording. If submission fails without accepting
work, discard/reset the buffer and abandon the still-unsubmitted recording.
Vulkan submission and completion cannot be inferred by this object: the caller
must report the submission transition and confirm completion. Forgetting to report
submission still violates the `abandon()` precondition; the library cannot inspect
a raw command buffer to detect that mistake.

Repeated retirement returns `invalid_argument`. Move construction and assignment
transfer ownership; an assignment destination must already be retired or empty.
Destroying or overwriting an active recording asserts in debug builds and
terminates in release builds, without waiting or releasing potentially in-flight
resources. An empty graph still returns a retirement object with this contract.

If recording fails, no submission occurs. Temporary recording allocations are
released, which can invalidate the unsubmitted command buffer. The error result
requires the caller to discard/reset that buffer before reuse. No GPU use of the
failed commands is permitted. This rule also applies to recording exceptions.
