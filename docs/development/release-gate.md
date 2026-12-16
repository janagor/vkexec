# Refactor release gate

The pre-refactor comparison uses `a42e8d7254d7f9ba63001cbe680a2b67c1c14aef`, the parent of the first implementation commit. The repository has no separate PR 0 baseline commit. Both builds used the pinned stdexec revision `ead186b1d8db3ebe37a946ff84a6ce08bf795153`.

## Distribution

| Module | Baseline installed / API headers | Final installed / API headers | Baseline / final public declarations | Baseline / final C++ lines |
|---|---:|---:|---:|---:|
| Core | 56 / 39 | 20 / 6 | 569 / 32 | 10,159 / 2,606 |
| Descriptor heap | 14 / 14 | — | 148 / — | 2,198 / — |
| Features | 10 / 10 | — | 27 / — | 450 / — |
| Graphics | 14 / 14 | — | 333 / — | 3,706 / — |
| Profiling | 8 / 6 | — | 44 / — | 1,154 / — |
| VMA | 8 / 8 | — | 98 / — | 1,458 / — |
| WSI | — | 1 / 1 | — / 5 | — / 256 |

The baseline had six exported vkexec targets when all modules were enabled. The final package exports one core target and optionally one WSI target. The baseline static core exported dependencies on the Vulkan SDK, stdexec and vk-bootstrap. The VMA target also exported VMA. The final core exports stdexec and Vulkan headers and uses the Vulkan loader and platform threads for execution. WSI links only the core and uses the same queue lock and host service. VMA, GLFW and setup dependencies are confined to their example, test, or benchmark builds.

To reproduce the inventory, install each checkout with its optional modules enabled (`vkexec_BUILD_PROFILING` and `vkexec_BUILD_VMA` at baseline, `vkexec_BUILD_WSI` on the final tree). Run the same inventory script from the final checkout for both prefixes.

```sh
python3 scripts/measure_distribution.py /path/to/checkout /path/to/prefix
```

The script counts vkexec-owned installed headers, with `detail` and `common` excluded from the API column. Public declarations are distinct Doxygen 1.17 declarations and overloads outside implementation namespaces. They count types and members at the source level. C++ lines count physical lines in the module's `include/` and `src/` trees, including implementation and test-seam code. They exclude third-party sources and generated build files.

The remaining public types have execution uses. The queue context owns command and completion infrastructure, provides a scheduler, and serializes direct calls to the borrowed queue. `record`, semaphore descriptors and submission options compose native commands and explicit Vulkan dependencies. The error value and Vulkan codes identify failed operations. WSI supplies two lazy operations and the acquired image status. Lowering, operation states and result helpers are implementation details.

## Benchmark comparison

Clang 22.1.8, Release, static linkage, Intel Core i5-12450H and Mesa 26.3.2 lavapipe. Measurements are medians of five runs of each case. Each operation records the listed number of dispatches and makes one submission.

At baseline, `vkexec_sequence` ran the previous backend's linear execution benchmark. Its sixteen dispatches reside in one callback. The final sixteen-dispatch case composes sixteen `record` adaptors. Both use the same shader, and the baselines provide a reference for the total execution cost across the architecture change. Differences in driver work, explicit command recording and the old fence versus current timeline retirement affect the results.

| Backend | Dispatches | Wall time (µs) | Process CPU time (µs) |
|---|---:|---:|---:|
| Baseline direct Vulkan | 1 | 25.0 | 27.7 |
| Final direct Vulkan | 1 | 24.6 | 27.7 |
| Baseline vkexec | 1 | 34.2 | 42.5 |
| Final vkexec | 1 | 37.4 | 43.2 |
| Baseline direct Vulkan | 16 | 125.7 | 162.7 |
| Final direct Vulkan | 16 | 124.7 | 164.7 |
| Baseline vkexec | 16 | 135.0 | 182.7 |
| Final vkexec | 16 | 140.2 | 183.6 |

These CPU measurements include driver and shader work executed in the lavapipe process. The final timestamp-instrumented cases measured 20.8 µs and 135.4 µs between Vulkan timestamps for direct Vulkan, and 21.4 µs and 125.9 µs for vkexec. The previous benchmark had no device timestamps. Both harnesses also ran 50 iterations per benchmark case with synchronization validation and verified the final buffer contents.

Follow the [benchmark guide](recording-benchmark.md) for the final tree. For the baseline build, use a throwaway checkout and make the `barrier::compute_to_compute(ctx, cmd)` call unconditional in `benchmark/linear_execution.hpp`. This applies the same cross-batch dependency before the first dispatch. Append `->MeasureProcessCPUTime()->UseRealTime()` to both registrations in `benchmark/compute_comparison.cpp` before building the same target. Use `--benchmark_filter='/(1|16)/'` on the baseline. Run both binaries with the same environment and timing arguments. On this host the process was pinned to CPUs 8–11 with `taskset -c 8-11`, using the lavapipe ICD and `LP_NUM_THREADS=2`. CPU scaling was enabled. Treat the results as diagnostic measurements.

## Validation

The installed consumer builds with Vulkan loader and headers available and uses public headers from a relocated prefix. The default Clang core-only package used Release with examples, tests and WSI disabled and left all sanitizer options unset. It verifies the complete vkexec target set, the core dependency allowlist, and the optional WSI component's behavior. The same fixture ran in Release across these configurations. CPack produced a core-only TGZ from the static Clang configuration.

| Build | Result |
|---|---|
| Clang 22.1.8 static core, top-level defaults for sanitizer, hardening, IPO and static analysis settings | Package compile, link and runtime smoke passed |
| Clang 22.1.8 static core, exceptions disabled, examples/tests/WSI disabled | Package compile, link and runtime smoke passed |
| Clang 22.1.8 shared core + WSI, exceptions disabled, examples/tests disabled | Package compile, link and runtime smoke passed |
| GCC 15.3 static core + WSI, examples/tests disabled | Package compile, link and runtime smoke passed |
| Clang 22.1.8 static core + WSI with all examples and the custom allocator example enabled, tests disabled | Example build and relocated package smoke passed |

The baseline had test categories for core, concurrency, device setup, graphics, descriptor heaps, profiling and VMA. The final suite retains core and concurrency cases and verifies native compute, graphics and explicit barriers through resource-execution integration tests. Deterministic WSI coverage includes retries, stop and acquire races, copied wait handles and failures after acquisition. Profiling-specific tests and tests of the removed recording hooks were deleted with those implementations. Coverage hooks and fault injection for surviving execution paths remain available.

- The full Clang warnings-as-errors build passed with validation, fault injection, WSI, VMA example and sample smoke testing enabled. CTest passed 130 headless cases, including 71 core, eight native Vulkan integrations, seven deterministic WSI and two concurrency tests. The synchronization-validation probe emitted its deliberate write-after-write hazard.
- ASan and UBSan passed 88 unit and integration test cases on lavapipe. The sandbox prevented LeakSanitizer from attaching, so the recorded run used `ASAN_OPTIONS=detect_leaks=0`.
- Host TSan passed both concurrency cases with the core library instrumented.
- Doxygen, the Sphinx HTML build with warnings treated as errors, and the documentation path checks passed.
- All 17 sample smoke tests passed under Xvfb with synchronization validation, including the ten-frame WSI example. Dedicated presentation queue families were unavailable on the test device.
- The hosted CI matrix retains the GCC 12, Clang 16 and MSVC 19.43 floor jobs. This local run did not execute those jobs or the macOS and Windows lanes.

Reproduce the headless and surface-backed checks with the configuration in [Testing](testing.md). The [sanitizer switches](sanitizers.md) instrument the execution libraries and test clients. Build the [relocated package target](building.md#install-and-consume-the-package) for each package configuration.
