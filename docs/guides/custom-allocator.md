# Custom allocators

Applications can allocate Vulkan buffers and images with Vulkan or an allocator of their choice. Keep the allocation owner alive through GPU completion and pass the Vulkan handles into native `vkexec::record` callbacks.

The [custom allocator example](https://github.com/janagor/vkexec/tree/main/examples/custom_allocator) enables VMA with `vkexec_BUILD_CUSTOM_ALLOCATOR_EXAMPLE`. Its local concept describes synchronous allocation of a mapped readback buffer. The buffer supplies a Vulkan handle for GPU work and invalidates its mapped memory before host readback.

```{literalinclude} ../../examples/custom_allocator/main.cpp
:language: cpp
:start-at: template<class A>
:end-at: static_assert(buffer_allocator<vma_allocator>);
```

The allocation concept and the VMA model are private to the example. See [Resources](../concepts/resources.md) for lifetime and synchronization rules.
