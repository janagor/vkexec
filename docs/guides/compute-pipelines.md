# Compute pipelines

Create a `VkShaderModule` from SPIR-V, then configure a `VkPipelineLayout` and create the pipeline with `vkCreateComputePipelines`. Prepare descriptors and calculate the dispatch dimensions required by the shader. Inside `vkexec::record`, bind the pipeline and descriptor sets, push any constants with `vkCmdPushConstants`, and call `vkCmdDispatch` or `vkCmdDispatchIndirect`.

Keep the Vulkan objects referenced by the commands alive through GPU retirement. The [compiled compute program](../examples/minimal-compute.md) shows setup, dispatch, synchronization, and readback.
