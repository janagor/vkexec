# Domain lowering

```{graphviz} diagrams/lowering.dot
```

## `vkexec::domain`

`domain::transform_sender()` calls `lower_vkexec_sender` when vkexec has a lowering for the operation. Otherwise it delegates to `stdexec::default_domain`, so ordinary stdexec algorithms remain composable.

## Semantic sender expressions

An algorithm such as `record(callback)` returns a stdexec sender adaptor closure. Piping it onto a child sender creates an expression shaped as `sender_expr<Tag, Data, Child>`. Recording expressions forward environment queries to the child sender. `on_queue(queue)` publishes the selected completion scheduler during composition. Construction does no Vulkan work.

## Domain lowering

```text
record(callback)
  -> recording expression
  -> domain::transform_sender()
  -> ordered tuple of callbacks
  -> recording submission sender
```

The domain collects contiguous recording callbacks and queue selection. A `schedule_sender` predecessor materializes directly into one recording submission. A host continuation uses `let_value` to preserve its completion dependency.
