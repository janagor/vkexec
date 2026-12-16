# Vulkan features and extensions

Applications enable Vulkan features and extensions when creating their device. The queue context borrows a Vulkan 1.3 device with synchronization2 and timeline semaphores enabled. It dispatches runtime calls through the Vulkan loader. The runtime submits with `vkQueueSubmit2` and waits on a private timeline semaphore for completion.

Applications resolve extension commands with `vkGetDeviceProcAddr` when needed and call them from `vkexec::record`. Core and extension commands can share one callback and submission.
