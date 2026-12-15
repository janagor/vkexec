# Execution

Native Vulkan recording, queue selection, and submission.

## Public headers

- [`<vkexec/execution.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/execution.hpp)
- [`<vkexec/pass.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/pass.hpp)

Caller-owned primary command buffers can use [`record_into()`](../record_into.md).
Its move-only `recorded_sequence` retains temporary resources until explicit `complete()` or `abandon()`.

## Representative declarations
