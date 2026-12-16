# Completion

Starting a Vulkan sender schedules work on the queue context. The operation state, context, and borrowed resources stay alive through terminal completion. The completion worker observes the queue timeline and returns the retired command buffer to the runtime. Successful completion then runs on the context host scheduler. Optional profiling results are available by the time downstream `set_value` runs.

Use `stdexec::sync_wait` at a blocking boundary. Value completion produces an engaged optional tuple, and stopped completion produces an empty optional. Connect a receiver to observe the same channels asynchronously.

[Errors](errors.md) describes the error types and how to recover them with standard sender algorithms.
