# Barriers

Record a native barrier between operations with dependent accesses. Use `vkCmdPipelineBarrier2` when synchronization2 is enabled, or `vkCmdPipelineBarrier` on a legacy device. Choose stages and access masks that match the producer and consumer. Placing the barrier in an adjacent `vkexec::record` callback keeps it in the same submission.

The [multi-pass compute example](../examples/multi-pass.md) makes the first dispatch's storage-buffer writes visible to the second dispatch.
