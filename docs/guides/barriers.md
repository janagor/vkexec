# Barriers

Place `barrier::compute_to_compute()` between passes with dependent accesses. It records a GPU memory and execution barrier in the same pass sequence. Barriers use legacy `vkCmdPipelineBarrier` with legacy stage and access flags. See the [compiled pass example](../examples/multi-pass.md).
