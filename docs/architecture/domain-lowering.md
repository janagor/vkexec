# Domain lowering

```{graphviz} diagrams/lowering.dot
```

## `vkexec::domain`

`domain::transform_sender()` calls `lower_vkexec_sender` when vkexec has a lowering for the operation. Otherwise it delegates to `stdexec::default_domain`, so ordinary stdexec algorithms remain composable.

## Semantic sender expressions

An algorithm such as `record(callback)` returns a stdexec sender adaptor closure. Piping it onto a child sender creates an expression shaped as `sender_expr<Tag, Data, Child>`. Recording expressions forward environment queries to the child sender. `on_queue(queue)` publishes the selected completion scheduler during composition. Construction does no Vulkan work.

Public composable algorithms should produce semantic expressions when the vkexec domain can lower them. Use `stdexec::sender_adaptor_closure` rather than a separate `operator|` mechanism.

## Domain lowering

```text
algorithm(args...) -> expr_closure<Tag, Data>
  -> sender_expr<Tag, Data, Child>
  -> domain::transform_sender()
  -> normalize_vkexec_expression()
  -> lower_vkexec_pass_step()
  -> typed Step -> pass_sequence_sender<Steps...>
```

`lower_vkexec_expression` expands composite operations before primitive steps are collected. A presentation expression materializes its complete submission at this stage so that later callbacks have a separate submission. `lower_vkexec_pass_step` turns a primitive operation into one recordable step. A `schedule_sender` predecessor materializes directly into a pass sequence. A host continuation or a presented sequence uses `let_value` to preserve its completion dependency.
