# vkexec

[![CI](https://github.com/janagor/vkexec/actions/workflows/ci.yml/badge.svg)](https://github.com/janagor/vkexec/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/janagor/vkexec/branch/main/graph/badge.svg)](https://codecov.io/gh/janagor/vkexec)
[![CodeQL](https://github.com/janagor/vkexec/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/janagor/vkexec/actions/workflows/codeql-analysis.yml)
[![Documentation](https://github.com/janagor/vkexec/actions/workflows/docs.yml/badge.svg)](https://janagor.github.io/vkexec/)

vkexec is a minimal stdexec execution backend for composing, submitting and awaiting native Vulkan commands.

## Record and wait

Given an application-owned Vulkan device, a transfer-capable queue and a mapped, host-visible buffer created with `VK_BUFFER_USAGE_TRANSFER_DST_BIT`, fill the buffer and make its bytes visible to the host.

```cpp
#include <vkexec/execution.hpp>
#include <utility>

vkexec::queue_context context{device, queue, queue_family_index};
auto scheduler = context.get_scheduler();
auto work = stdexec::schedule(scheduler)
  | vkexec::record([buffer](VkCommandBuffer cmd) {
      vkCmdFillBuffer(cmd, buffer, 0, VK_WHOLE_SIZE, 0x12345678);
      VkMemoryBarrier2 to_host{};
      to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
      to_host.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      to_host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      to_host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      to_host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo dependency{};
      dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
      dependency.memoryBarrierCount = 1;
      dependency.pMemoryBarriers = &to_host;
      vkCmdPipelineBarrier2(cmd, &dependency);
    });
auto completed = stdexec::sync_wait(std::move(work));
```

With a value completion, invalidate the mapped range if its memory is noncoherent, then read the result. Keep the buffer and memory alive through terminal completion. Keep the device and queue alive through context destruction. The [first program](docs/getting-started/first-program.md) walks through a complete compute example.

## Execution contract

- Building and connecting senders can allocate host state. Vulkan execution starts when the operation starts, with native recording and submission dispatched to the context's host worker.
- Adjacent compatible `record` callbacks on the same queue share a command buffer and a submission. Host continuations, scheduler transitions, and explicit submission configuration boundaries preserve their ordering. Supply your own barriers and [semaphore dependencies](docs/architecture/synchronization.md).
- Value completion means the GPU submission has retired. A standalone `stdexec::schedule` submits and awaits a queue marker. Vulkan failures deliver `vkexec::error` with the exact result. Throwing callbacks use the exception channel in exception-enabled builds.
- Stop can prevent a submission. Once submitted, work retires before terminal completion. Keep borrowed Vulkan objects and the operation state alive until then.
- Use one context per queue. Hold its `lock_queue()` around direct Vulkan operations on that queue. Release the lock before starting or waiting for work that needs it. Destroy the context after all schedulers, senders and operations using it have finished.

See the [execution model](docs/concepts/execution-model.md) for composition and error handling.

## Install

CMake 3.29+, C++20, NVIDIA stdexec and a Vulkan SDK or system loader development package are required. The Vulkan device must support Vulkan 1.3 with synchronization2 and timeline semaphores enabled. The [compiler support](docs/development/compiler-support.md) page lists the CI floor lanes.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dvkexec_PACKAGING_MAINTAINER_MODE=ON \
  -DBUILD_TESTING=OFF -Dvkexec_BUILD_EXAMPLES=OFF
cmake --build build --config Release
cmake --install build --config Release --prefix /path/to/vkexec-prefix
```

Set `CMAKE_PREFIX_PATH` to the install prefix when configuring the downstream project.

```cmake
find_package(vkexec CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vkexec::vkexec)
```

## Optional presentation

Enable `vkexec_BUILD_WSI` to install `vkexec::wsi`. Image acquisition transfers the acquired-image obligation even if cancellation races with a successful Vulkan call. Present completion reports the host call's result. The application owns the swapchain, recovery, and semaphore reuse. The [presentation guide](docs/guides/presentation.md) covers the frame example and its GPU-completion-first composition.

Build the tutorial programs with `vkexec_BUILD_EXAMPLES=ON`. The [custom allocator example](examples/custom_allocator/README.md) has its own enable switch and uses VMA entirely in application code.

## Documentation

[Getting started](docs/getting-started/index.md) · [API reference](docs/api/index.md) · [Migration guide](docs/concepts/api-migration.md) · [Building and testing](docs/development/building.md) · [Release validation](docs/development/release-gate.md)

The project is under active development and has yet to make a compatibility commitment. [Apache License 2.0](LICENSE).
