# Creating a queue context

Create your Vulkan instance and physical and logical device as part of application setup. Enable synchronization2 and timeline semaphores on a Vulkan 1.3 device, then pass the device, queue and queue family index to `vkexec::queue_context`.

The [compute walkthrough](../getting-started/first-program.md) shows this split using the headless example fixture. See [Using an existing Vulkan queue](adopting-context.md) for the lifetime and synchronization contract.
