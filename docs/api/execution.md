# Execution

Native Vulkan recording, queue selection, and submission.

## Public headers

- [`<vkexec/execution.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/execution.hpp)
- [`<vkexec/pass.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/pass.hpp)
- [`<vkexec/submission_options.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/submission_options.hpp)

Use the same native recording callable directly with a caller-owned command buffer when managing submission yourself. Use `stdexec::sync_wait` to consume a vkexec sender synchronously.

See [Synchronization](../architecture/synchronization.md) for recording with external binary or timeline semaphore dependencies.
