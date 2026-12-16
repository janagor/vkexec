# Execution

Native Vulkan recording, queue selection, and submission.

## Public headers

- [`<vkexec/execution.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/execution.hpp)
- [`<vkexec/record.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/record.hpp)
- [`<vkexec/submission_options.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec/submission_options.hpp)

Use the same native recording callable directly with a caller-owned command buffer when managing submission yourself. Use `stdexec::sync_wait` to consume a vkexec sender synchronously.

See [Synchronization](../architecture/synchronization.md) for recording with external binary or timeline semaphore dependencies.

The optional [`<vkexec_wsi/wsi.hpp>`](https://github.com/janagor/vkexec/blob/main/include/vkexec_wsi/wsi.hpp) provides `wsi::acquire_next_image` and `wsi::present`. See [Presentation](../guides/presentation.md) for lifetimes and status handling.
