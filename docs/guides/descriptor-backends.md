# Descriptor binding

The existing descriptor-set path uses a descriptor schema to describe shader bindings and a resource table to supply their Vulkan handles. Applications can also configure Vulkan descriptor sets directly and bind them with `vkCmdBindDescriptorSets` inside `vkexec::record`.

For native `VK_EXT_descriptor_heap` commands, enable the Vulkan extension and its features on your device, resolve its entry points with `vkGetDeviceProcAddr`, and call them from a recording callback. The application owns the heap buffers, descriptor placement, pipeline configuration, and synchronization.
