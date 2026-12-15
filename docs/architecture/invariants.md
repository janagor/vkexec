# Architectural invariants

- Public execution APIs use stdexec vocabulary and semantic sender expressions.
- `vkexec::domain` lowers vkexec operations and delegates unrelated operations to `stdexec::default_domain`.
- Adjacent compatible recording callbacks run in order in one command buffer and one submission. Host continuations separate recording submissions.
- Developers supply memory barriers, layout transitions, and cross-submission synchronization explicitly.
- Starting a recording posts work to the context host agent. A blocking consumer waits for GPU completion.
- Successful GPU completion transfers to the context host scheduler before publishing profiling results and delivering value completion.
- Execution uses Vulkan handles and does not depend on a concrete allocator; VMA is optional.
- Application code owns Vulkan pipelines and descriptors and binds them in recording callbacks.
- Cancellation uses `set_stopped`. Vulkan failures use `set_error(vkexec::error)`, and a throwing recording callback delivers `set_error(std::exception_ptr)` in exception-enabled builds.
- Execution objects retain the shared runtime; resources requiring explicit `context` cleanup are destroyed while the public facade is available.
- Private stdexec APIs, vk-bootstrap types, and extension-specific entry points remain behind their boundaries.
