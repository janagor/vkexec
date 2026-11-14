# Linear execution benchmarks

Enable `vkexec_BUILD_BENCHMARKS` and build the benchmark targets. `vkexec_graph_recording_benchmark` compares manual Vulkan recording with external sequence recording. `vkexec_compute_comparison_benchmark` compares manual recording/submission/fence waiting with ordered vkexec compute execution. All synchronization is explicit; each submitted iteration uses one command buffer and one submission. Vulkan is required.
