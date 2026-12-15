# Resource and ownership model

```{graphviz} diagrams/ownership.dot
```

## Borrowed execution resources

Applications own the Vulkan buffers, images, pipelines, layouts, and descriptor sets referenced by recording callbacks. Command recording receives a native command buffer and consumes Vulkan handles. The execution backend creates its own command pools and completion objects. It never needs an application buffer or image allocator.

The [custom allocator example](../guides/custom-allocator.md) demonstrates how a program can use a VMA allocation with a native recording callback.

## Lifetime rules

The operation state remains valid until the operation completes. Schedulers, senders, operation states, and submit scopes retain the execution runtime after the public context is destroyed. Vulkan objects referenced by submitted commands must remain valid until GPU completion. State referenced by `after_gpu()` must remain valid until that callback has run. Adopted instance and device lifetime remains the embedder's responsibility until all users of the retained runtime are gone.
