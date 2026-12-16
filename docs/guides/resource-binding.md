# Resource binding

Create descriptor set layouts that match the shader interface, allocate sets from a Vulkan descriptor pool, and write the buffer or image descriptors. Bind the sets in the recording callback with `vkCmdBindDescriptorSets`. Keep the descriptors and their referenced resources valid through completion.

Applications using descriptor-buffer or descriptor-heap extensions enable their features and resolve their commands. Record those native commands with the same adaptor. See the [compute example](../examples/minimal-compute.md).
