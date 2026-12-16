# vkexec

[![CI](https://github.com/janagor/vkexec/actions/workflows/ci.yml/badge.svg)](https://github.com/janagor/vkexec/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/janagor/vkexec/branch/main/graph/badge.svg)](https://codecov.io/gh/janagor/vkexec)
[![CodeQL](https://github.com/janagor/vkexec/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/janagor/vkexec/actions/workflows/codeql-analysis.yml)
[![Documentation](https://github.com/janagor/vkexec/actions/workflows/docs.yml/badge.svg)](https://janagor.github.io/vkexec/)

vkexec is a C++20 stdexec backend for composing asynchronous Vulkan compute and graphics work. It is an evolving project. Review the public headers and examples when adopting an API.

## Example

Pass a caller-created Vulkan device and queue to `vkexec::queue_context`, then record using your Vulkan pipeline and descriptor set.

```cpp
vkexec::queue_context ctx{device, queue, queue_family_index};
auto work = stdexec::schedule(ctx.get_scheduler())
  | vkexec::record([=](VkCommandBuffer cmd) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                              0, 1, &set, 0, nullptr);
      vkCmdDispatch(cmd, group_count, 1, 1);
    });
auto completion = stdexec::sync_wait(std::move(work));
```

Keep borrowed handles valid through GPU completion. The [compiled compute example](examples/compute_execution.cpp) includes an explicit memory barrier and mapped-memory invalidation before reading the GPU results. See the [first program](docs/getting-started/first-program.md) for the setup and result check.

## Execution model

- Construction and connection are lazy with respect to Vulkan execution.
- Adjacent compatible recordings run in order in one command buffer and submit once.
- Developers supply barriers, image layout transitions, and cross-submission synchronization explicitly.
- `start()` queues native recording and submission on the context host agent. Value completion follows GPU retirement.
- A standalone `schedule` sender submits a queue marker and completes after it retires.
- Supply external binary and timeline semaphore dependencies with [submission options](docs/architecture/synchronization.md).
- `stdexec::sync_wait()` is an explicit blocking boundary.

## What vkexec provides

- A stdexec scheduler and lazy recording senders with GPU completion.
- One native recording adaptor for compute, graphics, transfer, and enabled extension commands.

Applications create pipelines and descriptors, allocate resources, and record resource bindings and barriers with Vulkan.

## Modules

| CMake target | Purpose |
|---|---|
| `vkexec::vkexec` | Core Vulkan execution |
| `vkexec::profiling` | Optional GPU timestamp profiling |
| `vkexec::wsi` | Optional image acquisition and presentation over caller-owned swapchains |

The [module architecture](docs/architecture/modules.md) explains their boundaries; CMake target definitions are authoritative for build options and dependencies.

The same `vkexec::*` target names are available from a source checkout and an installed prefix. For an installed package:

```cmake
find_package(vkexec CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vkexec::vkexec)
```

Configure with `-Dvkexec_BUILD_WSI=ON` and link `vkexec::wsi` to compose acquisition and presentation with native recordings. See the [presentation guide](docs/guides/presentation.md).

The opt-in [custom allocator example](examples/custom_allocator/README.md) demonstrates using VMA from application code. Fetched dependencies with upstream install rules are installed alongside vkexec. Externally supplied dependencies remain external; consumers also need the ordinary platform Vulkan SDK or loader development files.

## Versioning

vkexec is under active development and has not yet had an official release.

Until the first release, the public API, source compatibility, and binary compatibility are not guaranteed. Breaking changes may occur at any time.

A formal versioning and compatibility policy will be established with the first release.

## Requirements

CMake 3.29+, C++20, and a Vulkan loader are required. CI checks GCC 12, Clang 16, and MSVC 19.43 floor lanes. Execution requires a Vulkan 1.3 device or software driver with synchronization2 and timeline semaphores enabled. The [build guide](docs/development/building.md) and [compiler support](docs/development/compiler-support.md) give details.

## Building

```sh
cmake -S . -B build -G Ninja -DBUILD_TESTING=ON -Dvkexec_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Documentation

The [documentation site](https://janagor.github.io/vkexec/) is generated from [`docs/`](docs/index.md). Start with [Getting started](docs/getting-started/index.md), then read [Concepts](docs/concepts/index.md), [Guides](docs/guides/index.md), [API reference](docs/api/index.md), [Architecture](docs/architecture/index.md), or [Development](docs/development/index.md).

## Examples

Compiled programs live in [`examples/`](examples/). The [examples guide](docs/examples/index.md) identifies the program for each workflow.

## License

[Apache License 2.0](LICENSE).
