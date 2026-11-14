# Synchronization

Pass sequences record commands in order on one queue. Developers supply explicit memory barriers, buffer barriers, and image barriers, including image layout transitions and queue-family ownership transfers. No resource state persists between submissions.

The barrier helpers use `VkPipelineStageFlags`, `VkAccessFlags`, and `vkCmdPipelineBarrier`. `queue_submit` supports explicit binary and timeline semaphore waits and signals. A timeline value of zero remains a timeline operation; the semaphore kind is explicit.

`stdexec::when_all` joins independent sender completions without inserting Vulkan synchronization. Use `let_value` for a host-observed retirement boundary, or explicit semaphore submissions for GPU-side dependencies. Fence retirement retains command pools and temporary descriptors until Vulkan work has finished, including cancellation and failure recovery.
