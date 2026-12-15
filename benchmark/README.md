# Linear execution benchmarks

Enable `vkexec_BUILD_BENCHMARKS` and build `vkexec_compute_comparison_benchmark` to compare direct Vulkan recording, submission, and fence waiting with ordered vkexec compute execution. All synchronization is explicit; each submitted iteration uses one command buffer and one submission. Vulkan is required.
