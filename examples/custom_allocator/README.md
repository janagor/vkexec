# Custom allocator example

This example uses Vulkan Memory Allocator (VMA) to allocate a host-visible transfer destination. It fills the buffer with a native Vulkan command in a `vkexec::record` callback, waits for GPU completion, and checks the mapped bytes.

```sh
cmake -S . -B build -Dvkexec_BUILD_EXAMPLES=OFF -Dvkexec_BUILD_CUSTOM_ALLOCATOR_EXAMPLE=ON
cmake --build build --target vkexec_custom_allocator
ctest --test-dir build -R '^vkexec\.examples\.custom_allocator$' --output-on-failure
```

The example requires a Vulkan loader and a Vulkan 1.3 compute-capable device with synchronization2 and timeline semaphores. It requests Vulkan validation layers when available. Run `build/examples/custom_allocator/vkexec_custom_allocator` directly if configured without CTest.

The `buffer_allocator` concept in `main.cpp` belongs to the example. The execution backend manages its command pools and leaves resource allocation to the application. The previous buffer and image allocation, mapping, flushing, invalidation, and address queries served application helpers. To substitute an allocator in this program, supply a movable `buffer_type` and implement `allocate_readback(VkDeviceSize)` returning a result containing `buffer_type`. The buffer exposes `handle()` as a `VkBuffer` and `readback()` as a result containing a view of its initialized bytes. Readback invalidates the mapped allocation when needed and reports failures. Allocation is synchronous and reports the original Vulkan error.

Keep the buffer alive until GPU work referencing it has completed. Its mapping remains valid for the buffer lifetime. Destroy the buffer before its allocator, and destroy the allocator before the Vulkan device. The example uses explicit GPU-to-host visibility and waits for retirement before reading the mapped allocation.

VMA is located or fetched only when this example is enabled. Its implementation is built into the example executable.
