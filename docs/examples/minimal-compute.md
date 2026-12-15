# Minimal compute

The compiled [`compute_execution.cpp`](https://github.com/janagor/vkexec/blob/main/examples/compute_execution.cpp) creates a Vulkan context, allocates position and velocity buffers, creates a Vulkan pipeline and descriptors, and uses `record` to submit the dispatch and its host-read barrier. Follow the [first program tutorial](../getting-started/first-program.md) for each step and the lifetime rules.

The central sender composition comes directly from the example:

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: sim_params const params
:end-at: if (!completed) { vkexec::examples::fail_check("Vulkan execution stopped"); }
```

The example uses `stdexec::sync_wait` to observe retirement before reading its buffers. [Completion](../concepts/completion.md) describes the standard value, error, and stopped behavior.
