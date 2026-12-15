# Ownership

Applications own the resources used by recording callbacks. Keep each Vulkan object alive through GPU completion and any `after_gpu` action that uses it. Schedulers retain the execution runtime. An adopted instance or device remains the embedder's responsibility and must outlive every user of the retained runtime.

Release all vkexec execution objects before C++ static object destruction begins. The process-wide runtime retirement agent shuts down during that phase, so schedulers, senders, and operation states should not be static or global objects.

See [Adopting a context](../guides/adopting-context.md), [Custom allocators](../guides/custom-allocator.md), and [the ownership architecture](../architecture/ownership.md).
