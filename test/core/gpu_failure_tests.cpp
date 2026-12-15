// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "gpu_failure_test_support.hpp"

TEST_CASE("retirement wait retries ordinary errors and preserves the first error", "[vkexec][gpu][failure]")
{
  constexpr int first_wait_fails = 1;
  constexpr int first_two_waits_fail = 2;
  for (int const failures : { first_wait_fails, first_two_waits_fail }) {
    retirement_wait_calls.store(0, std::memory_order_relaxed);
    retirement_wait_failures.store(failures, std::memory_order_relaxed);
    REQUIRE(vkexec::detail::wait_for_retirement(VK_NULL_HANDLE, 0, nullptr, scripted_retirement_wait)
            == VK_ERROR_OUT_OF_HOST_MEMORY);
    REQUIRE(retirement_wait_calls.load() == failures + 1);
  }
}

TEST_CASE("retirement wait accepts device loss", "[vkexec][gpu][failure]")
{
  REQUIRE(
    vkexec::detail::wait_for_retirement(VK_NULL_HANDLE, 0, nullptr, lost_retirement_wait) == VK_ERROR_DEVICE_LOST);
}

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

TEST_CASE("injected wait failure keeps event-blocked GPU work alive until retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();

  VkEventCreateInfo event_info{};
  event_info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent gate{ VK_NULL_HANDLE };
  REQUIRE(vkCreateEvent(ctx->device(), &event_info, nullptr, &gate) == VK_SUCCESS);
  auto blocker = event_blocked_scope(*ctx, gate);
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence blocker_fence{ VK_NULL_HANDLE };
  REQUIRE(vkCreateFence(ctx->device(), &fence_info, nullptr, &blocker_fence) == VK_SUCCESS);
  std::array<VkCommandBuffer, 1> const commands{ blocker.cmd_ };
  REQUIRE(ctx->submit(vkexec::queue_submit{ .command_buffers_ = commands, .fence_ = blocker_fence }).has_value());

  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(VK_ERROR_DEVICE_LOST, std::memory_order_relaxed);
  std::binary_semaphore failure_seen{ 0 };
  wait_failure_seen.store(&failure_seen, std::memory_order_release);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_for_fences_ = fail_wait_once;
  dispatch_reset const installed{ dispatch, *ctx };
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  bool const injected = failure_seen.try_acquire_for(completion_timeout);
  source.request_stop();
  VkResult const blocker_status = vkGetFenceStatus(ctx->device(), blocker_fence);
  bool const completed_while_blocked = counts.completions_.load(std::memory_order_acquire) != 0;

  VkResult const signaled = vkSetEvent(ctx->device(), gate);
  bool const completed = counts.wait();
  VkResult const blocker_wait = vkWaitForFences(ctx->device(), 1, &blocker_fence, VK_TRUE, UINT64_MAX);
  wait_failure_seen.store(nullptr, std::memory_order_release);
  blocker.release();
  vkDestroyFence(ctx->device(), blocker_fence, nullptr);
  vkDestroyEvent(ctx->device(), gate, nullptr);

  REQUIRE(injected);
  REQUIRE(blocker_status == VK_NOT_READY);
  REQUIRE_FALSE(completed_while_blocked);
  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(blocker_wait == VK_SUCCESS);
  REQUIRE(completed);
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());
  auto retry = stdexec::sync_wait(empty_recording(*ctx));
  REQUIRE(retry.has_value());
}

TEST_CASE("pending GPU submissions retire exactly once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();

  VkDevice const device = ctx->device();
  VkEventCreateInfo event_info{};
  event_info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent gate{ VK_NULL_HANDLE };
  REQUIRE(vkCreateEvent(device, &event_info, nullptr, &gate) == VK_SUCCESS);
  auto blocker = event_blocked_scope(*ctx, gate);
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence blocker_fence{ VK_NULL_HANDLE };
  REQUIRE(vkCreateFence(device, &fence_info, nullptr, &blocker_fence) == VK_SUCCESS);
  std::array<VkCommandBuffer, 1> const commands{ blocker.cmd_ };
  REQUIRE(ctx->submit(vkexec::queue_submit{ .command_buffers_ = commands, .fence_ = blocker_fence }).has_value());

  submit_gate submissions;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  gate_reset const active{ submissions };
  dispatch_reset const installed{ dispatch, *ctx };
  {
    stdexec::inplace_stop_source first_stop;
    stdexec::inplace_stop_source second_stop;
    terminal_counts first_counts;
    terminal_counts second_counts;
    auto first = stdexec::connect(
      empty_recording(*ctx), recording_receiver{ .counts_ = &first_counts, .token_ = first_stop.get_token() });
    auto second = stdexec::connect(
      empty_recording(*ctx), recording_receiver{ .counts_ = &second_counts, .token_ = second_stop.get_token() });
    stdexec::start(first);
    stdexec::start(second);
    bool const first_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
    first_stop.request_stop();
    submissions.release_.release();
    bool const second_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
    submissions.release_.release();
    bool const first_completed_early = first_counts.completions_.load(std::memory_order_acquire) != 0;
    bool const second_completed_early = second_counts.completions_.load(std::memory_order_acquire) != 0;

    VkResult const signaled = vkSetEvent(device, gate);
    bool const first_completed = first_counts.wait();
    bool const second_completed = second_counts.wait();
    VkResult const blocker_wait = vkWaitForFences(device, 1, &blocker_fence, VK_TRUE, UINT64_MAX);
    blocker.release();
    vkDestroyFence(device, blocker_fence, nullptr);
    vkDestroyEvent(device, gate, nullptr);
    REQUIRE(first_submitted);
    REQUIRE(second_submitted);
    REQUIRE(signaled == VK_SUCCESS);
    REQUIRE(blocker_wait == VK_SUCCESS);
    REQUIRE_FALSE(first_completed_early);
    REQUIRE_FALSE(second_completed_early);
    REQUIRE(first_completed);
    REQUIRE(second_completed);
    REQUIRE(first_counts.stopped_.load() == one_completion);
    REQUIRE(second_counts.values_.load() == one_completion);
    REQUIRE(first_counts.exactly_one());
    REQUIRE(second_counts.exactly_one());
  }
}

// NOLINTEND(readability-function-cognitive-complexity)
