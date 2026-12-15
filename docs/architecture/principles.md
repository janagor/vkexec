# Design principles

## stdexec is the execution vocabulary

Vulkan work composes as stdexec senders and sender adaptors. vkexec adds a Vulkan interpretation of that vocabulary, not a separate task system.

## Describe work first, execute later

Building a pipeline describes work. It does not record commands or submit to a queue. The sender/receiver protocol controls execution.

## Typed composition by default

Recording sequences preserve the concrete callable types through lowering. Runtime-variable command counts use ordinary C++ loops inside recording callbacks.

## GPU execution is asynchronous

On successful submission, a pass sequence's `start()` returns without waiting for the GPU. Blocking belongs at an explicit synchronous consumer such as `sync_wait`.

## Native Vulkan commands

Recording callbacks use Vulkan handles and commands directly. Applications configure pipelines, descriptors, and Vulkan features before recording.

## Ownership is explicit

Execution uses borrowed Vulkan handles. Owning wrappers and allocation protocols are separate layers. The application owns the Vulkan instance and device.

The core provides command recording and submission on one queue at a time. Applications supply the Vulkan synchronization required by their commands.
