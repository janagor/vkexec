# First compute program

This walkthrough follows the compiled [`compute_execution.cpp`](https://github.com/janagor/vkexec/blob/main/examples/compute_execution.cpp) program. Build it with `-Dvkexec_BUILD_EXAMPLES=ON`, then run the `compute_execution` executable in your build tree. It uses precompiled SPIR-V, two host-visible buffers, one compute dispatch, and a result check.

## Create a context

The example creates a Vulkan 1.3 device with validation when available. It then supplies the device, its compute queue and the queue family index to `vkexec::queue_context`.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: auto device = vkexec::examples::require_value
:end-at: vkexec::queue_context ctx{
```

The queue context owns its command pools and completion workers. Its scheduler carries the vkexec execution domain into later sender composition.

## Allocate resources

The example allocates and maps two host-visible buffers with Vulkan. They hold positions and velocities, initialized to `0.0F` and `initial_velocity`. The simulation passes the Vulkan handles to its descriptor set.

```{literalinclude} ../../examples/compute_execution.cpp
:language: cpp
:start-at: auto positions =
:end-at: initial_velocity));
```

The application chooses how to allocate Vulkan buffers, including raw Vulkan allocation, VMA, or a custom allocator.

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

The example's pipeline, descriptor state, and buffers are destroyed before the context. The Vulkan device outlives the queue context. Each object captured by a recording stays valid until its submission retires.

Continue with [multi-pass execution](../examples/multi-pass.md) and [resource ownership](../concepts/ownership.md).
