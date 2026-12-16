# Recording benchmarks

The compute comparison submits a native shader that updates a host-visible buffer. Each iteration records one or sixteen dispatches with a compute memory barrier before each dispatch and a final GPU-to-host barrier. The first dispatch can read the previous iteration's writes to the same buffer. The direct Vulkan case records and submits one command buffer with a fence. The vkexec case uses one `record` adaptor per dispatch. Compatible adaptors fuse into one submission and the benchmark waits for the entire batch to retire. Both cases verify the buffer contents after timing.

```sh
cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Dvkexec_PACKAGING_MAINTAINER_MODE=ON -Dvkexec_BUILD_BENCHMARKS=ON \
  -DBUILD_TESTING=OFF -Dvkexec_BUILD_EXAMPLES=OFF
cmake --build build-bench --target vkexec_compute_comparison_benchmark
build-bench/benchmark/vkexec_compute_comparison_benchmark \
  --benchmark_min_time=0.25s --benchmark_min_warmup_time=0.1 \
  --benchmark_repetitions=5 --benchmark_out=recording.json --benchmark_out_format=json
```

The benchmark distinguishes three measures.

| Measure | Includes |
|---|---|
| Wall time | Recording, submission, host waiting, and observed completion. Device, pipeline, buffer and query-pool setup are outside the timed interval. |
| Process CPU time | CPU work on the calling thread, the execution service and driver threads. With a software Vulkan implementation, the process also executes the shader. |
| `gpu_ns` | Elapsed Vulkan timestamp time between the first and last command regions. The optional `timestamps:1` cases insert two timestamp writes and read them after retirement, with host readback excluded from the timed interval. A queue family without timestamp support omits the counter. |

Use `--benchmark_filter=timestamps:0` for the CPU and wall-time cases without timestamp instrumentation. The `submissions` counter is one for each case. The regression test independently intercepts Vulkan submission to verify that an adjacent recording chain issues one submit with a single command buffer and waits for retirement. [Submission test source](https://github.com/janagor/vkexec/blob/main/test/core/pass_sequence_fault_tests.cpp)

See the [release gate](release-gate.md#benchmark-comparison) for the comparison with the pre-refactor backend.
