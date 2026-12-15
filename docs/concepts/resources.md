# Resources

Recording callbacks can capture Vulkan buffers, images, pipelines, layouts, and descriptor sets. The application creates and manages these objects and controls the commands that reference them.

vkexec does not query allocator state or allocate memory for application resources.

Lifetime and synchronization remain application responsibilities. Keep owners alive until GPU completion, flush mapped writes before device use, invalidate mapped readback where required, and place barriers between conflicting GPU accesses. Read [Custom allocators](../guides/custom-allocator.md) for a VMA example and [Barriers](../guides/barriers.md) for pass-local ordering.
