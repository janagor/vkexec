# API migration

| Previous API | Replacement |
|---|---|
| `context`, `factory::make_context`, `factory::adopt_context`, `vkexec::features` | Create the Vulkan device and enable its features in the application. Borrow its handles with `queue_context`. |
| `compute_queue`, `graphics_queue`, `on_queue` | Schedule on `queue_context::get_scheduler()` for the intended queue. |
| `compute_pass`, `custom_pass`, `<vkexec/pass.hpp>` | Include `<vkexec/record.hpp>` and pass a native recording callback to `record`. The umbrella is `<vkexec/execution.hpp>`. |
| Pipeline, descriptor, dispatch-geometry, and barrier helpers | Prepare native Vulkan objects and dependencies in the application. Record native bindings, dispatches and barriers. |
| Automatic resource or lifetime policy | Keep the resources alive and synchronize their Vulkan uses in application code. |
| `vkexec::vma` and the allocator concept | See the [example-local VMA adapter and concept](../guides/custom-allocator.md). Depend on VMA in your own resource layer as needed. |
| `vkexec::vkexec_graphics` | Record native graphics commands and compose optional `vkexec::wsi` senders. See [Presentation](../guides/presentation.md). |
| `vkexec::ext_descriptor_heap` | Enable the extension, resolve its entry points and call them from a recording. |
| `vkexec::profiling` | Record native timestamp queries and read them after GPU retirement. The [benchmark](../development/recording-benchmark.md) demonstrates this with a caller-owned query pool. |
| `vkexec::sync_wait` and related helpers | Consume with `stdexec::sync_wait`. Use `stdexec::upon_error` and `stdexec::upon_stopped` to handle the respective channels. |
| `record_into` and manual lifecycle operations | Invoke the native callable directly on a caller-owned command buffer, or use `record` for library-managed submission. |
| `vkexec::result` and related utility helpers | Use the application's own result type. Recover sender failures through `vkexec::error` and the stdexec error channel. |

Runtime-variable recording fits in a native callback using ordinary C++ control flow. Use `stdexec::when_all` to join independent operations and `stdexec::let_value` to compose a new Vulkan sender from upstream values.
