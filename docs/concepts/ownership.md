# Ownership

Applications own the resources used by recording callbacks. Keep each Vulkan object alive through GPU completion and any `after_gpu` action that uses it. Schedulers, senders, and operations borrow the queue context. Release them before destroying it. The application owns the Vulkan device and queue and keeps them alive through context destruction.

See [Using an existing Vulkan queue](../guides/adopting-context.md), [Custom allocators](../guides/custom-allocator.md), and [the ownership architecture](../architecture/ownership.md).
