# Synchronization

Recordings issue native memory, buffer, and image barriers. The application supplies the stage and access scopes, layout transitions, and queue-family ownership transfers.

Use `vkexec::record(commands, options)` for a batch that waits on or signals external semaphores. For example, this recording waits for a timeline value and signals a binary semaphore that another Vulkan operation can wait on.

```cpp
std::array waits{vkexec::semaphore_op{upload_done, upload_value, VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT}};
std::array signals{vkexec::semaphore_op{render_done, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}};
auto frame = stdexec::schedule(graphics.get_scheduler())
           | vkexec::record(draw_commands, {.waits = waits, .signals = signals})
           | vkexec::record(final_transition);
stdexec::sync_wait(std::move(frame));
```

Set options on the first recording of a batch. Further plain recordings can fuse with it. For another configured batch, start a new chain with `schedule`. Use `let_value` if that chain must start after the previous submission retires. Use `when_all` to join independent sender completions. A join does not add GPU dependencies.

Construction copies the descriptor entries. Copying a copyable closure or sender copies its entries. Connecting a sender copies or moves them into the operation state. The Vulkan handles remain borrowed.

- Use zero for binary semaphore values and arrange one wait per signal. Submit the signal before its wait, or put the signal in an earlier batch of the same queue submission.
- For timeline semaphores, supply valid wait and increasing signal values within the device's timeline limits. Satisfy the wait with a signal from an earlier submission on the same queue, an independent submission on another queue, or a host signal. A signal in a later submission on the same queue is ordered after the recording's internal retirement signal, which depends on the wait. That creates a dependency cycle. Arrange for the signal to execute even if a related sender stops or fails.
- Supply stage masks supported by the selected queue and enabled device features. The stage must cover the accesses that depend on the wait or must precede the signal. vkexec passes the values and masks through.
- Keep semaphores alive until all their Vulkan uses have retired. Completion of a rendering submission gives the retirement guarantee for that submission. A later presentation can still be using its wait semaphore.

The context uses a private timeline semaphore for runtime retirement. It submits an all-commands timeline signal in the same `vkQueueSubmit2` call as the recording. When a batch defines external signals, the internal signal uses a following batch so retirement covers those signals as well. See the [Vulkan semaphore signal ordering rules](https://docs.vulkan.org/spec/latest/chapters/synchronization.html#synchronization-semaphores-signaling).
