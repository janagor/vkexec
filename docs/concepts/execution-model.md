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

## Graphics draw completion

All `draw` overloads and `draw_layers` use asynchronous fence completion by default:

```cpp
auto work = stdexec::schedule(ctx.get_scheduler())
            | vkexec::draw(presenter, pipeline, 3)
            | stdexec::then([] {
                // The submitted rendering commands have retired.
              });
stdexec::sync_wait(std::move(work));
```

Construction and connection perform no frame acquisition, recording, or submission.
`start()` retains the existing presenter acquisition and recreation behavior, records
and submits a frame, presents it, and registers completion with the context fence
agent. It does not wait for the new submission to retire. Acquisition can still wait
for a reusable frame slot or swapchain image; this API does not promise wait-free
acquisition. A successful fence completion says nothing about when the image appears
on the display.

`set_value()` follows retirement of the submitted GPU commands. When acquisition
returns no frame (for example, while suspended or requiring swapchain recreation),
the draw succeeds immediately without submitting work. `set_error(vkexec::error)`
reports registration, acquisition, recording, submission, presentation, or wait
failure. A presentation failure after successful submission is held until safe
retirement. Wait-registration storage is prepared before acquiring a frame, so its
allocation failure cannot abandon submitted work.

Cancellation is cooperative. Stop is sampled before acquisition, which is the frame
commit point: an observed stop there produces `set_stopped()` without acquiring or
submitting a frame. Once acquired, the frame finishes submission and presentation;
a stop observed by the fence agent produces `set_stopped()` only after retirement.
An execution error takes precedence over cancellation. A late stop may race with
successful completion.

Draw senders expose `vkexec::domain` and make no completion-scheduler guarantee,
including on immediate no-frame completion. Fence completions and their inline
continuations can run on the completion agent. Use an explicit scheduler transfer
when a continuation needs a particular execution context. Keep continuations short
so they do not delay observation of other fences.

Keep the connected operation state and all borrowed presenter, pipeline, mesh,
descriptor, and GPU resources alive through the terminal completion callback. A
terminal callback may destroy its operation state. Serialize host access to a
presenter; sequential starts may leave several draw senders in flight. The
presenter tracks each slot's outstanding completion registration. When a retired
slot cycles before its registration completes, it receives a fresh fence and the
old registration owns the old fence until its callback finishes. The worker
releases observation before delivering the terminal signal, allowing a continuation
to start another draw safely. Callers do not manage hidden frame-fence reuse.

The graphics `vkexec::submit` selector, its header, and the `draw_*async_sender`
types have been removed. Remove `| vkexec::submit` from existing draw pipelines;
the remaining `draw_sender`, `draw_mesh_sender`, `draw_layers_sender`,
`draw_bind_sender`, and `draw_mesh_bind_sender` types all use fence completion.

Draw failures after acquisition also retire their presentation resources. Before a
successful draw submission, failed recording or submission discards the unfinished
command buffer and asynchronously submits a clear recovery frame using the acquired
image semaphore. The original error is delivered only after this cleanup fence
retires. This can present a cleared frame on an execution failure; it does not turn
the failed draw into success. A following draw can reuse the presenter normally.

If cleanup cannot submit, or presentation fails after submission, the presenter is
marked for recreation before terminal completion (after retirement when submitted).
Its logical frame is closed, and `needs_resize()` is true. Call `resize()` with a
nonzero extent to recreate the swapchain and repair affected synchronization at the
existing recreation idle boundary. Until then, acquisition returns no frame. The
failure path retains the affected images, fences and semaphores rather than freeing
resources that could still be in use. It adds no device-wide idle or fence wait to
`start()`.

The completion worker keeps pending/active registrations in lists, transfers nodes
with `splice`, and polls a bounded stack array of fences. These worker operations
perform no host allocation after registration. A defensive worker allocation-fault
fallback uses the existing retirement cleanup before error delivery; it never
releases a submitted loan merely because polling failed. Receiver continuations
and Vulkan driver internals remain outside this host-allocation guarantee.

A draw terminal callback may release its operation state and the last presenter or
context owners on the completion worker. Contexts use a custom runtime deleter:
final release on either runtime worker transfers the still-live runtime to the
process-wide retirement executor without allocating. That executor joins the
workers after the completion callback returns, then destroys Vulkan resources.
Receiver completion therefore stays on the fence agent without joining or deleting
that agent from its own callback. The internal retirement future is fulfilled only
after those joins and resource destruction, rather than merely when the last
shared owner expires.
