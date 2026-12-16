# Architecture overview

The diagrams below are generated from checked-in DOT source.

```{graphviz} diagrams/modules.dot
```

## Layer diagram

```text
stdexec sender pipeline
    -> vkexec::record expressions
    -> vkexec::detail::domain lowering
    -> ordered recording callbacks
    -> connect() / operation state
    -> start() / command recording and queue submission
    -> GPU / timeline completion
    -> context host agent
    -> set_value / set_error / set_stopped
```

## Module boundaries

```text
vkexec::vkexec               core execution
vkexec::wsi                  optional acquisition and presentation
```

Applications set up graphics pipelines, enable extensions, and record their commands through the core. Windowed applications can use native presentation or compose the optional WSI senders.
