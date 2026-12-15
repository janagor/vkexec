# Descriptor and extension architecture

## Descriptor schema

`descriptor_schema<...>` is the compile-time shader/resource contract. It validates logical binding slots and can derive classic descriptor-set layouts. It expresses semantics, not physical heap placement.

## Resource table

`resource_table` holds logical runtime buffer, image-view, and sampler bindings with Vulkan handles, sizes, and layouts. It has no descriptor-heap indices, strides, or mapped heap bytes.

## Descriptor-set lowering

The existing descriptor-set strategy maps schema and resource table bindings to set layouts, writes, and binding commands. Schema-derived layouts preserve explicit slots. Handwritten layout descriptions may use positional bindings.

## Core requirements

Context creation merges library baseline requirements with caller requirements. Callers cannot remove required floors. Adopted contexts report the capabilities enabled by their embedder.

## Promoted Vulkan features

`vkexec_features` provides helpers for capabilities available through core Vulkan versions or promoted extension paths. Negotiated API version and enabled features determine the available implementation path.

## Native Vulkan extensions

Applications enable extension features at device creation, resolve their commands with `vkGetDeviceProcAddr`, and issue calls through `record`. The same callback can use core and extension commands.

## Adding a new pass algorithm

Define a semantic algorithm/CPO that returns a `stdexec::sender_adaptor_closure` expression with a tag and data. For a primitive operation, define a step satisfying the pass-step recording contract and a `lower_vkexec_pass_step(Tag, Data, Env)` customization. Keep recording mechanics in the step.

## Adding a composite semantic operation

Define `lower_vkexec_expression(...)` to expand the operation into other semantic expressions. Expansion must make structural progress and must not introduce an intermediate submission boundary. Let normal pass collection gather the resulting primitives.

## Runtime-variable recording

Use `record(callback)` and normal C++ loops for variable command counts. Static composition retains `pass_sequence_sender<Steps...>` and concrete step types.
