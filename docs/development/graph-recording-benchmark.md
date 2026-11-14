# Linear execution benchmarks

The recording benchmark compares direct Vulkan commands with `record_into`. Submission and compute comparison benchmarks compare direct Vulkan recording, queue submission, and fence waiting with a vkexec ordered sequence. Each case records 1, 16, or 128 dispatches with explicit compute barriers. Submitted cases use one command buffer and one submission. Context, buffer, and pipeline setup are excluded from timing.

Build the optional benchmark targets and run with Google Benchmark filters. Vulkan must be available. Counters report passes and submissions per iteration. These measurements include command-buffer allocation and recording; submitted cases also include host-observed retirement. They do not measure dependency planning.
