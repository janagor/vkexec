# Ordered GPU recording implementation

The Vulkan domain collects adjacent recording callbacks and their queue selection into a private tuple. It lowers a sequence rooted at `schedule` to a single fenced submission, with completion delivered on the context host agent. An ordinary host continuation completes before the next Vulkan batch starts.

The command-buffer lease is returned after retirement. Application pipeline, descriptor, buffer, and image objects are borrowed by the callbacks. The optional profiler adds timestamp commands and publishes the samples after successful retirement.

See [Ordered GPU recordings](../concepts/pass-sequences.md) for composition and [External recording](../record_into.md) for caller-owned command buffers.
