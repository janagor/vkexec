# Contexts and schedulers

A `vkexec::queue_context` owns the command pools, queue lock, host worker, and completion worker for one Vulkan queue. The application creates the Vulkan device, enables the features, and supplies the queue and its family index. The context borrows the Vulkan handles.

`stdexec::schedule(ctx.get_scheduler())` describes a marker on that queue. A standalone marker completes after the GPU reaches it. An adjacent chain of `vkexec::record` callbacks shares a submission with the marker.

Use a separate queue context for each distinct queue. Compose dependent work with `stdexec::let_value` and start the next recording chain with the intended scheduler. A scheduler compares equal to copies from the same queue context. All schedulers, senders and connected operation states must be released before destroying their context.

See [Using an existing Vulkan queue](../guides/adopting-context.md) for the device and queue contract and [Ownership](ownership.md) for teardown rules.
