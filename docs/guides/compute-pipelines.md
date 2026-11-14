# Compute pipelines

Create a pipeline resource with precompiled SPIR-V, layout description, bindings, push constants, and local size. Bind storage resources, then pipe `compute_pass` onto a sender scheduled on the context. The [compiled compute execution program](../examples/minimal-compute.md) shows the full sequence.
