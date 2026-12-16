# Cancellation

A receiver may request stop through the sender/receiver protocol. The runtime checks for stop before recording and again under the queue lock immediately before submission. A stop observed by that final check prevents submission. Once the check commits to submission, a later stop cannot revoke the GPU work.

After successful retirement, the host worker checks for stop before committing successful completion. A stop observed by that check produces `set_stopped`. A later request leaves the terminal decision in effect. Execution failures take precedence over a requested stop.

A caller waiting with `stdexec::sync_wait` receives a disengaged optional for stopped completion. Keep the operation state, context, and borrowed resources alive through terminal completion. When using external semaphores, arrange that stopping a producer cannot leave a submitted consumer waiting indefinitely. See [Synchronization](../architecture/synchronization.md) and [Error handling](../architecture/errors.md).
