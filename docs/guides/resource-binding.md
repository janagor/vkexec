# Resource binding

Create descriptor set layouts that match the shader interface, allocate sets from a Vulkan descriptor pool, and write the buffer or image descriptors. Bind the sets in the recording callback with `vkCmdBindDescriptorSets`. Keep the descriptors and their referenced resources valid through completion.

See [Descriptor binding](descriptor-backends.md) and the [compute example](../examples/minimal-compute.md).
