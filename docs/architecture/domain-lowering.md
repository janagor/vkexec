# Domain lowering

```{graphviz} diagrams/lowering.dot
```

## `vkexec::detail::domain`

`domain::transform_sender()` recognizes the private recording expression. It inherits the standard transformations from `stdexec::default_domain`.

## Semantic sender expressions

`record(callback)` returns a stdexec sender adaptor closure. Piping it onto a sender stores the recording callback and its predecessor. The expression forwards environment queries to the predecessor. Vulkan work starts after the sender is connected and started.

## Domain lowering

```text
record(callback)
  -> recording expression
  -> domain::transform_sender()
  -> ordered tuple of callbacks
  -> recording submission sender
```

The domain gathers adjacent recordings into an ordered tuple. A sequence starting at `schedule` becomes one submission. After a host continuation with known queue affinity, `let_value` starts the next recording batch after the predecessor completes.

The pinned stdexec revision provides the domain and sender-tag customization points. The `detail/stdexec_compat.hpp` header isolates its child-type trait, used to prove that a chain of `then` continuations preserves a known recording queue.
