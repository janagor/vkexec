// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "gpu_failure_test_support.hpp"

TEST_CASE("retirement wait retries ordinary errors and preserves the first error", "[vkexec][gpu][failure]")
{
  constexpr int first_wait_fails = 1;
  constexpr int first_two_waits_fail = 2;
  for (int const failures : { first_wait_fails, first_two_waits_fail }) {
    retirement_wait_calls.store(0, std::memory_order_relaxed);
    retirement_wait_failures.store(failures, std::memory_order_relaxed);
    REQUIRE(
      vkexec::detail::wait_for_retirement(VK_NULL_HANDLE, {}, scripted_retirement_wait) == VK_ERROR_OUT_OF_HOST_MEMORY);
    REQUIRE(retirement_wait_calls.load() == failures + 1);
  }
}

TEST_CASE("retirement wait accepts device loss", "[vkexec][gpu][failure]")
{ REQUIRE(vkexec::detail::wait_for_retirement(VK_NULL_HANDLE, {}, lost_retirement_wait) == VK_ERROR_DEVICE_LOST); }

#if !defined(_WIN32)
TEST_CASE("persistent retirement wait errors invoke the fatal policy", "[vkexec][gpu][failure]")
{
  pid_t const child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    execl(VKEXEC_RETIREMENT_FATAL_HELPER_PATH, VKEXEC_RETIREMENT_FATAL_HELPER_PATH, nullptr);
    std::_Exit(EXIT_FAILURE);
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  REQUIRE(WIFEXITED(status));
  REQUIRE(WEXITSTATUS(status) == fatal_exit_code);
}
#endif

TEST_CASE("record observes pre-requested cancellation before Vulkan submission", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  submit_gate gate;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  gate_reset const active{ gate };
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  source.request_stop();
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.stopped_.load() == one_completion);
  REQUIRE(counts.exactly_one());
  REQUIRE(gate.calls_.load() == 0);
}

TEST_CASE("record observes cancellation after successful queue submission", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  submit_gate gate;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  gate_reset const active{ gate };
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  bool const submitted = gate.submitted_.try_acquire_for(completion_timeout);
  source.request_stop();
  gate.release_.release();

  REQUIRE(submitted);
  REQUIRE(counts.wait());
  REQUIRE(gate.calls_.load() == one_completion);
  REQUIRE(counts.stopped_.load() == one_completion);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("record ignores cancellation after terminal notification", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  source.request_stop();
  REQUIRE(counts.values_.load() == one_completion);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("record observes stop at the queue-locked submission decision", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  submit_gate gate;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  gate_reset const active{ gate };
  dispatch_reset const installed{ dispatch, *ctx };
  std::binary_semaphore recorded{ 0 };
  auto sender = stdexec::schedule(ctx->get_scheduler())
                | vkexec::record([&](VkCommandBuffer /*cmd*/) noexcept -> void { recorded.release(); });
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(std::move(sender), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  bool entered{};
  {
    auto const lock = ctx->lock_queue();
    stdexec::start(operation);
    entered = recorded.try_acquire_for(completion_timeout);
    source.request_stop();
  }
  // Release the fault gate if an incorrect implementation commits anyway.
  gate.release_.release();
  REQUIRE(counts.wait());
  CHECK(entered);
  CHECK(counts.stopped_.load() == one_completion);
  CHECK(counts.exactly_one());
  CHECK(gate.calls_.load() == 0);
}

TEST_CASE("injected wait failure retains GPU resources and rejects work after loss", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(VK_ERROR_DEVICE_LOST, std::memory_order_relaxed);
  std::binary_semaphore failure_seen{ 0 };
  wait_failure_seen.store(&failure_seen, std::memory_order_release);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_semaphores_ = fail_wait_once;
  dispatch_reset const installed{ dispatch, *ctx };
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(
    wait_recording(*ctx, gate.get()), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  bool const injected = failure_seen.try_acquire_for(completion_timeout);
  source.request_stop();
  bool const completed_while_blocked = counts.completions_.load(std::memory_order_acquire) != 0;

  VkResult const signaled = gate.signal(gate_open);
  bool const completed = counts.wait();
  wait_failure_seen.store(nullptr, std::memory_order_release);

  REQUIRE(injected);
  REQUIRE_FALSE(completed_while_blocked);
  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(completed);
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());

  terminal_counts rejected;
  auto retry = stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &rejected, .token_ = {} });
  stdexec::start(retry);
  REQUIRE(rejected.wait());
  CHECK(rejected.errors_.load() == one_completion);
  CHECK(rejected.error_code_.load() == VK_ERROR_DEVICE_LOST);
  CHECK(rejected.exactly_one());
}

namespace {
VkCommandPool first_pool{};
VkCommandPool second_pool{};

auto VKAPI_CALL observe_overlapped_pools(VkDevice device,
  VkCommandBufferAllocateInfo const *info,
  VkCommandBuffer *commands) -> VkResult
{
  if (first_pool == VK_NULL_HANDLE) {
    first_pool = info->commandPool;
  } else {
    second_pool = info->commandPool;
  }
  return vkAllocateCommandBuffers(device, info, commands);
}
}// namespace

TEST_CASE("pending GPU submissions keep separate pools and retire exactly once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  submit_gate submissions;
  vkexec::detail::test_vulkan_dispatch dispatch;
  first_pool = VK_NULL_HANDLE;
  second_pool = VK_NULL_HANDLE;
  dispatch.allocate_command_buffers_ = observe_overlapped_pools;
  dispatch.queue_submit_ = checkpoint_submit;
  gate_reset const active{ submissions };
  dispatch_reset const installed{ dispatch, *ctx };
  stdexec::inplace_stop_source first_stop;
  terminal_counts first_counts;
  terminal_counts second_counts;
  auto first = stdexec::connect(
    wait_recording(*ctx, gate.get()), recording_receiver{ .counts_ = &first_counts, .token_ = first_stop.get_token() });
  auto second = stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &second_counts, .token_ = {} });
  stdexec::start(first);
  stdexec::start(second);
  bool const first_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
  first_stop.request_stop();
  submissions.release_.release();
  bool const second_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
  submissions.release_.release();
  bool const first_completed_early = first_counts.completions_.load(std::memory_order_acquire) != 0;
  bool const second_completed_early = second_counts.completions_.load(std::memory_order_acquire) != 0;

  VkResult const signaled = gate.signal(gate_open);
  bool const first_completed = first_counts.wait();
  bool const second_completed = second_counts.wait();
  REQUIRE(first_submitted);
  REQUIRE(second_submitted);
  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE_FALSE(first_completed_early);
  REQUIRE_FALSE(second_completed_early);
  REQUIRE(first_completed);
  REQUIRE(second_completed);
  CHECK(first_pool != VK_NULL_HANDLE);
  CHECK(second_pool != VK_NULL_HANDLE);
  CHECK(first_pool != second_pool);
  REQUIRE(first_counts.stopped_.load() == one_completion);
  REQUIRE(second_counts.values_.load() == one_completion);
  REQUIRE(first_counts.exactly_one());
  REQUIRE(second_counts.exactly_one());
}

// NOLINTEND(readability-function-cognitive-complexity)
