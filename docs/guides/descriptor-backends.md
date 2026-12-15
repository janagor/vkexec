# Descriptor binding

Configure Vulkan descriptor sets on the application device and bind them with `vkCmdBindDescriptorSets` inside `vkexec::record`.

For native `VK_EXT_descriptor_heap` commands, enable the Vulkan extension and its features on your device, resolve its entry points with `vkGetDeviceProcAddr`, and call them from a recording callback. The application owns the heap buffers, descriptor placement, pipeline configuration, and synchronization.
