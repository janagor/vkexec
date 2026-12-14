# First compute program

This walkthrough follows the compiled [`compute_execution.cpp`](https://github.com/janagor/vkexec/blob/main/examples/compute_execution.cpp) program. Build it with `-Dvkexec_BUILD_EXAMPLES=ON`, then run the `compute_execution` executable in your build tree. It uses precompiled SPIR-V, two host-visible buffers, one compute dispatch, and a result check.

## Create a context

`factory::make_context` creates vkexec's Vulkan execution context. The example enables validation layers. Its example helper waits for the factory sender and extracts the context; applications can use the public `vkexec::sync_wait` or `vkexec::try_sync_wait_value` boundaries.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: auto ctx = vkexec::examples::sync_wait_value
:end-at: auto allocator = vkexec::examples::make_vma_allocator(*ctx);
```

The context owns or coordinates the device, queues, command pool, and completion machinery. Its scheduler carries the vkexec execution domain into later sender composition.

## Allocate resources

The optional VMA module supplies an allocator. Two owning buffers hold positions and velocities, initialized to `0.0F` and `initial_velocity`. The example passes their Vulkan handles to the simulation's descriptor set.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: auto positions = vkexec::examples::sync_wait_value
:end-at: initial_velocity));
```

Allocation is independent of context adoption. An application that already owns a device can adopt it and still choose VMA, a custom allocator, or its own raw buffers.

## Create the pipeline and bind the buffers

The precompiled shader updates velocity and position. The example's `simulation_pipeline` uses Vulkan calls to create the shader module, compute pipeline, pipeline layout, and descriptor set. Its two storage-buffer bindings carry the handles and sizes of the mapped buffers.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: simulation_pipeline resources
:end-at: .range = velocities.byte_size() } });
```

The GLSL source and generated SPIR-V header are in `examples/shaders/compute_execution/`. Regenerate the header with `python3 scripts/regenerate_embedded_shaders.py` using `glslangValidator`. Keep both buffers and descriptor state alive until GPU completion.

## Compose and execute the sender

The scheduler selects the compute queue. The first `record` callback binds the pipeline and descriptor set, pushes simulation parameters, and dispatches. The second callback adds a barrier from shader writes to host reads. The adjacent recordings share one submission.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: sim_params const params
:end-at: vkexec::examples::sync_wait_graph(std::move(work));
```

Use `stdexec::sync_wait(sender)` to wait on the calling thread or connect a receiver to observe completion asynchronously. The example helper presents errors consistently in exception and no-exception builds. Read [the execution model](../concepts/execution-model.md) for the sender lifecycle.

## Check the result

After waiting for GPU retirement, the example invalidates both mapped buffers and checks their beginning, middle, and end against the expected position and damped velocity.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: float const expected_v
:end-at: vkexec execution sim ok:
```

## Release resources

The example's pipeline and descriptor state, VMA buffers, and allocator are destroyed before the context. For an adopted context, the embedder's Vulkan objects must outlive the vkexec context and every submitted operation.

Continue with [multi-pass execution](../examples/multi-pass.md) and [resource ownership](../concepts/ownership.md).
