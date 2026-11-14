# Vulkan and vkexec compute comparison

Use the dedicated `unixlike-clang-benchmark` CMake preset for performance runs.
It sets Release with explicit `-O3 -DNDEBUG` for C and C++, enables benchmarks
and runtime GLSL compilation, and disables sanitizers, coverage, hardening,
clang-tidy, and cppcheck. Its separate build directory avoids reusing the earlier
release cache. The original cache had empty Release/RelWithDebInfo flag strings:
Ninja rules for vkexec, the benchmark executable, and Google Benchmark lacked
both optimization flags and NDEBUG, and included hardening and library assertions.
The earlier measurements must not be treated as optimized-release comparisons.

Commands to run manually (no build or benchmark is run by editing this suite):

```sh
cmake --preset unixlike-clang-benchmark
cmake --build out/build/unixlike-clang-benchmark --target vkexec_compute_comparison_benchmark
```

Before collecting results, inspect `compile_commands.json` in that build directory
for the executable, `src/vkexec` sources, and Google Benchmark sources. Verify
optimization and NDEBUG, and check that there are no sanitizer flags or assertion
defines such as `_GLIBCXX_ASSERTIONS` or `_GLIBCXX_DEBUG`. Compiler wrappers and
Nix environment flags can still add options beyond the CMake preset. Archive the
actual compile commands and CMake cache with results. A directory or preset name
alone does not establish the effective build configuration.

## Workload and experiment matrix

All backends use the same unsigned integer shader, pipeline, descriptors, and
ping-pong buffers: `output = input * 3 + 1`, with 32-bit wraparound. There are
1K, 64K, or 1M elements; 1, 4, 16, or 64 dispatches; and 256 threads per workgroup.
There is one compute queue and one logical workload per execution iteration.
Both buffers are initialized before each execution and every final output element
is checked after completion. Initialization and validation are outside timing.
The buffer fixture is local to `benchmark/` and requires coherent, host-visible
storage memory. Setup errors and validation failures skip with errors.

| Experiment prefix | Backends | Cases | Main timed interval |
| --- | --- | --- | --- |
| `Compute/` | RawVulkanMatched, RawVulkanOptimized, VkexecRecordInto, VkexecOwned | 48 | Construction through completion |
| `ComputeRecording/` | RawVulkanMatched, RawVulkanOptimized, VkexecRecordInto | 36 | Command reset/begin, recording, end |
| `ComputePlanning/` | Vkexec | 12 | Dependency and synchronization planning |

Recording-only experiments still submit, wait, and validate each workload outside
measurement. Graph construction is also excluded from their main time. Planning
experiments create the same workload resources and graph outside timing, but do
not execute GPU work. Owned execution is combined by its public API and has no
recording-only entry. Do not subtract independent experiment timings.

## Synchronization baselines and GPU intervals

`RawVulkanMatched` snapshots the graph's synchronization plan during setup and
lowers it to Vulkan barrier structs before measurement. Recording then uses direct
Vulkan calls, one call per planned buffer barrier, in planner order. It preserves
stage masks, access masks, buffer ranges, and queue-family indices. It uses the
context's core/KHR synchronization2 procedure when enabled and otherwise uses
legacy barriers with the library's scope conversion performed outside timing.
This intentionally uses planner metadata as a synchronization oracle; it is not
an independent assessment of the planner's optimality. Plans with image or
after-pass barriers are rejected rather than silently approximated.

`RawVulkanOptimized` is independent of that plan during recording: one legacy
global compute memory dependency between dispatches makes writes visible to
subsequent reads and orders prior reads before the next ping-pong write. It also
binds the same pipeline and descriptor set per pass. “Optimized” describes this
simplified synchronization strategy, not a measured performance guarantee.

All backends finish with the same shader-write to host-read memory barrier.
For caller-owned execution, timestamps surround the entire raw recording or
`record_into` call plus this readback barrier. Compute callbacks contain only
dispatch recording. Owned graphs instead append separate resource-free start and
end marker passes around all compute passes; the end marker includes readback
synchronization. `record_sync_batch` emits before/after synchronization around
each callback, so these markers enclose all compute synchronization. Setup rejects
multiple execution batches. The markers add two callbacks to owned execution;
this overhead is included. Timestamp support, valid-bit masking, and retrieval
errors are handled explicitly. `gpu_ns` is omitted on unsupported queues.

Matching parameters and call granularity is a source-level parity check, not a
captured driver-command audit. Use a Vulkan capture or API trace in a separate
validation run to verify emitted calls before interpreting GPU-time differences.
Do not collect performance numbers under capture. No GPU parity or speedup claim
is made by these changes alone.

## Counters and allocations

| Counter | Meaning per workload |
| --- | --- |
| `construction_ns` | Graph construction (empty bookkeeping interval for raw) |
| `recording_ns` | Caller-owned reset/begin, recording, end; includes record-into planning |
| `submit_completion_ns` | Caller submission, fence wait, and graph retirement |
| `owned_execution_ns` | Combined owned planning, recording, submission, completion |
| `construction_cpp_allocations` | Calling-thread C++ allocations during graph construction |
| `recording_cpp_allocations` | Calling-thread C++ allocations during caller-owned recording, including record-into planning |
| `execution_cpp_allocations` | Calling-thread C++ allocations during submission/completion or combined owned execution |
| `planning_cpp_allocations` | Isolated planning allocations in `ComputePlanning/` |
| `gpu_ns` | GPU interval enclosing compute synchronization and readback barrier |
| `command_buffers`, `queue_submissions` | Known counts for caller-owned backends |
| `buffer_barriers` | Matched raw buffer barriers |
| `compute_memory_barriers` | Optimized raw global compute dependencies |
| `planned_buffer_barriers`, `planned_batches` | Graph planner counts collected outside timing |
| `host_memory_barriers` | Explicit final readback dependency in every execution |

Counters for phases excluded from the main recording-only interval remain
available as diagnostics. Allocation counts exclude driver mallocs, C allocations,
and worker-thread allocations, including owned planning/recording on workers.
They are not total memory costs. `recording_allocations.cpp` and `.hpp` are tracked
repository files shared by benchmark executables. Planned batches are not
observed submissions; owned submission and command-buffer totals remain
uninstrumented. Main elapsed wall time reports workloads per second for execution
experiments; recording-only throughput reports recordings per second.

## Stable collection and result handling

A single invocation with warmup and retained repetition samples:

```sh
mkdir -p out/results
./out/build/unixlike-clang-benchmark/benchmark/vkexec_compute_comparison_benchmark \
  --benchmark_filter='^Compute/' \
  --benchmark_min_time=1s --benchmark_min_warmup_time=0.5 \
  --benchmark_repetitions=10 --benchmark_display_aggregates_only=true \
  --benchmark_report_aggregates_only=false \
  --benchmark_out=out/results/compute-comparison.json --benchmark_out_format=json
```

For order-balanced collection, use the runner. For each configuration it rotates
the seeded backend order so every backend occupies every position once, using
separate processes. This reduces consistent backend-order bias; it does not
interleave individual iterations or guarantee identical thermal conditions.
The full execution matrix requires 192 invocations, each with ten repetitions by
default. Begin with a small configuration:

```sh
python3 benchmark/run_compute_comparison.py --elements 1024 --passes 16 \
  --output out/results/compute-smoke
python3 benchmark/run_compute_comparison.py --output out/results/compute-balanced
python3 benchmark/run_compute_comparison.py --experiment recording \
  --output out/results/compute-recording-balanced
```

The output directory must be new. The runner retains each invocation's JSON and
a manifest with commands, execution order, seed, platform, and relevant Vulkan/Nix
environment variables. It stops on a process failure, missing data, or benchmark
error. JSON includes individual repetition samples; aggregate-only console output
does not discard them. Keep results under ignored `out/results/`; the initial JSON
was moved there as `compute-comparison-initial.json` rather than discarded.

Record driver version, GPU/CPU power and clock conditions, validation-layer
settings, and background load alongside the manifest. The context explicitly
disables requested validation layers, but externally forced Vulkan layers must
also be disabled for measurement. Report variation and individual samples, not
only medians. CPU scaling warnings require control or documentation of actual
power conditions; these scripts do not change system power settings.

Branch/join compute and offscreen graphics remain follow-up workloads after
these experiments have been built and verified on the target device.
