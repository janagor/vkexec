# stdexec composition

vkexec uses stdexec senders, sender adaptors, receivers, and completion channels. `stdexec::schedule(ctx->get_scheduler())` provides a sender whose environment advertises both the vkexec domain and the scheduler for value completion. Pipe `vkexec::record(callback)` onto this sender to record native Vulkan commands.

The domain interprets vkexec semantic operations. Unrelated stdexec algorithms are delegated to the default domain, so ordinary sender composition remains available. A pass adaptor requires a predecessor whose value completion is guaranteed on the vkexec scheduler; a domain-only environment does not claim that scheduling guarantee.

Successful recording reaches `set_value()` after GPU completion. Vulkan failures reach `set_error(vkexec::error)`. Throwing callbacks reach `set_error(std::exception_ptr)` in exception-enabled builds. Cancellation reaches `set_stopped()` after any submitted work retires. The scheduler guarantee applies to value completion. See [Completion](completion.md) and [Domain lowering](../architecture/domain-lowering.md).
