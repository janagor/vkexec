# Architecture overview

The diagrams below are generated from checked-in DOT source.

```{graphviz} diagrams/modules.dot
```

## Layer diagram

```text
stdexec sender pipeline
    -> vkexec semantic expressions
    -> vkexec::domain normalization and lowering
    -> typed primitive pass steps
    -> pass_sequence_sender<Steps...>
    -> connect() / operation state
    -> start() / command recording and queue submission
    -> GPU / fence completion
    -> context host agent
    -> after_gpu callbacks
    -> set_value / set_error / set_stopped
```

## Module boundaries

```text
vkexec                       core execution and allocator-neutral abstractions
  +-- vkexec_features        promoted/core Vulkan capability helpers
  +-- vkexec_profiling       optional GPU timestamps
  `-- vkexec_vma             optional allocation implementation
```

Applications set up graphics pipelines, enable extensions, and record their commands through the core. The windowed examples use the Vulkan WSI entry points directly.
