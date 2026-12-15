#include "native_device.hpp"

#include <csignal>
#include <cstdlib>
#include <exception>
#include <utility>

#include <stdexec/execution.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>
#include <vkexec/sync_wait.hpp>

namespace {
constexpr int context_unavailable_exit_code = 125;
constexpr int retirement_guard_exit_code = 77;
}// namespace

// Fresh process: Vulkan drivers may start threads, so never fork a live context.
auto main() -> int
{
  auto made = vkexec::examples::native_device::make();
  if (!made) { return context_unavailable_exit_code; }
  auto const queue = made->queue();
  vkexec::queue_context ctx{ made->device(), queue.queue_, queue.family_ };
  auto opened = vkexec::detail::submit_scope::open(ctx);
  if (!opened) { return EXIT_FAILURE; }
  auto scope = vkexec::expected_take(opened);
  auto recording = vkexec::record_into(
    ctx, scope.cmd_, stdexec::schedule(ctx.get_scheduler()), { vkexec::detail::context_access::queue_info(ctx) });
  if (!recording) { return EXIT_FAILURE; }
  std::set_terminate([]() -> void { std::_Exit(retirement_guard_exit_code); });
  (void)std::signal(SIGABRT, [](int signal_number) -> void {
    (void)signal_number;
    std::_Exit(retirement_guard_exit_code);
  });
  // Intentionally leave recording active. Both the debug assertion and the
  // release termination guard must stop the process with the sentinel code.
  return EXIT_SUCCESS;
}
