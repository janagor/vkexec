# Synchronization

Pass sequences record commands in order on one queue. Developers supply explicit memory barriers, buffer barriers, and image barriers, including image layout transitions and queue-family ownership transfers. No resource state persists between submissions.

Recording callbacks issue native barriers with `vkCmdPipelineBarrier2` when synchronization2 is enabled or `vkCmdPipelineBarrier` on a legacy device. For cross-submission synchronization, `queue_submit` accepts explicit binary semaphore waits and signals with legacy stage flags.

`stdexec::when_all` joins independent sender completions without inserting Vulkan synchronization. Use `let_value` for a host-observed retirement boundary, or explicit semaphore submissions for GPU-side dependencies. Fence retirement keeps command-buffer leases alive until Vulkan work has finished, including cancellation and failure recovery.
