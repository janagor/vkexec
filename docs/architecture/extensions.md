# Vulkan features and extensions

Applications enable Vulkan features and extensions when creating their device. The queue context borrows a Vulkan 1.3 device with synchronization2 and timeline semaphores enabled. It dispatches runtime calls through the Vulkan loader. Submission and completion currently use the existing Vulkan submit and fence path; the synchronization2 and timeline submission changes are planned for PR 7.

Applications resolve extension commands with `vkGetDeviceProcAddr` when needed and call them from `vkexec::record`. Core and extension commands can share one callback and submission.
