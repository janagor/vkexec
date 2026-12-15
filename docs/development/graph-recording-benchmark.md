# Linear execution benchmarks

The compute comparison benchmark compares direct Vulkan recording, submission, and fence waiting with an ordered vkexec recording. Each case records 1, 16, or 128 dispatches with explicit compute barriers. Each iteration uses one command buffer and one submission. Context, buffer, and pipeline setup are excluded from timing.

Enable `vkexec_BUILD_BENCHMARKS` and run `vkexec_compute_comparison_benchmark` with Google Benchmark filters. Vulkan must be available. Counters report passes and submissions per iteration. These measurements include command-buffer allocation, recording, and host-observed retirement. The direct Vulkan case creates a command pool before timing begins and reuses it across iterations after GPU retirement.
