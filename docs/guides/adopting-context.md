# Using an existing Vulkan queue

Create the Vulkan 1.3 device with `VkPhysicalDeviceVulkan12Features::timelineSemaphore` and `VkPhysicalDeviceVulkan13Features::synchronization2` enabled. Get an unprotected command-capable queue from that device and supply its actual family index.

```cpp
#include <vkexec/execution.hpp>

vkexec::queue_context ctx{device, queue, queue_family_index};
auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::record(record_commands);
auto completion = stdexec::sync_wait(std::move(work));
```

The constructor rejects null handles and `VK_QUEUE_FAMILY_IGNORED` with `std::invalid_argument`. Host allocation or worker creation can also throw. A no-exception build terminates on construction failure. The constructor uses the Vulkan loader and relies on the application for device feature enablement and valid handles. Recording commands must be supported by the selected queue.

Create one active context per `VkQueue`. For direct Vulkan host calls on that queue, hold the guard returned by `ctx.lock_queue()` around each call. Release the guard before starting or waiting for work that needs the same queue. Other Vulkan queues use their own synchronization.

Finish submitted work and release all schedulers, senders, operation states, and scopes before destroying the context. Stop concurrent operations on the context and its queue, and destroy the context from outside its worker callbacks. The destructor joins the workers and releases owned resources. It leaves the borrowed device and queue live and does not wait for unrelated queues. The application can then destroy its device and instance.
