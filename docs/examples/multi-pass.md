# Multi-pass compute

The compiled [`passes.cpp`](https://github.com/janagor/vkexec/blob/main/examples/passes.cpp) adds to a buffer, places a compute-to-compute barrier, then multiplies it. The two passes and barrier compose as one ordered sequence. The final check expects `(initial + add) * scale`.

```{literalinclude} ../../examples/passes.cpp
:language: cpp
:start-at: auto dispatch =
:end-before: if (auto result = values.invalidate()
```

The middle callback records a Vulkan memory barrier to make the first dispatch’s writes visible to the second. Both dispatches and the barrier share one submission. See [Pass sequences](../concepts/pass-sequences.md) and [Barriers](../guides/barriers.md).
