// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "gpu_failure_test_support.hpp"

namespace {
std::binary_semaphore *loss_wait_started{};
std::atomic<VkResult> loss_fence_before_wait{};

auto VKAPI_CALL lose_submitted_device(VkQueue queue,
  std::uint32_t count,
  VkSubmitInfo const *submissions,
  VkFence fence) -> VkResult
{
  auto const result = vkQueueSubmit(queue, count, submissions, fence);
  return result == VK_SUCCESS ? VK_ERROR_DEVICE_LOST : result;
}

auto VKAPI_CALL observe_loss_wait(VkDevice device,
  std::uint32_t count,
  VkFence const *fences,
  VkBool32 wait_all,
  std::uint64_t timeout) -> VkResult
{
  if (auto *started = std::exchange(loss_wait_started, nullptr)) {
    loss_fence_before_wait.store(vkGetFenceStatus(device, *fences), std::memory_order_relaxed);
    started->release();
  }
  return vkWaitForFences(device, count, fences, wait_all, timeout);
}
}// namespace

TEST_CASE("record reports injected queue submission failure once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  injected_submit_result.store(VK_ERROR_OUT_OF_HOST_MEMORY, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_OUT_OF_HOST_MEMORY);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("submit loss waits for GPU retirement before delivering the original error", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  bool marker{};
  SECTION("native recording") { marker = false; }
  SECTION("queue marker") { marker = true; }

  vkexec::test::command_buffer blocked_commands{ ctx->device() };
  REQUIRE(blocked_commands.begin(ctx->queue_family()) == VK_SUCCESS);
  VkEventCreateInfo event_info{};
  event_info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent reached = VK_NULL_HANDLE;
  REQUIRE(vkCreateEvent(ctx->device(), &event_info, nullptr, &reached) == VK_SUCCESS);
  vkCmdSetEvent(blocked_commands.cmd_, reached, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  auto const ended = vkEndCommandBuffer(blocked_commands.cmd_);
  if (ended != VK_SUCCESS) { vkDestroyEvent(ctx->device(), reached, nullptr); }
  REQUIRE(ended == VK_SUCCESS);

  VkSemaphoreTypeCreateInfo type{};
  type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  create_info.pNext = &type;
  VkSemaphore gate = VK_NULL_HANDLE;
  auto const created = vkCreateSemaphore(ctx->device(), &create_info, nullptr, &gate);
  if (created != VK_SUCCESS) { vkDestroyEvent(ctx->device(), reached, nullptr); }
  REQUIRE(created == VK_SUCCESS);

  constexpr std::uint64_t release_value = 1;
  VkTimelineSemaphoreSubmitInfo timeline{};
  timeline.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  timeline.waitSemaphoreValueCount = 1;
  timeline.pWaitSemaphoreValues = &release_value;
  VkPipelineStageFlags const wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo blocker{};
  blocker.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  blocker.pNext = &timeline;
  blocker.waitSemaphoreCount = 1;
  blocker.pWaitSemaphores = &gate;
  blocker.pWaitDstStageMask = &wait_stage;
  blocker.commandBufferCount = 1;
  blocker.pCommandBuffers = &blocked_commands.cmd_;
  auto const submitted = [&]() -> VkResult {
    auto const guard = ctx->lock_queue();
    return vkQueueSubmit(ctx->queue(), 1, &blocker, VK_NULL_HANDLE);
  }();
  if (submitted != VK_SUCCESS) {
    vkDestroySemaphore(ctx->device(), gate, nullptr);
    vkDestroyEvent(ctx->device(), reached, nullptr);
  }
  REQUIRE(submitted == VK_SUCCESS);

  std::binary_semaphore waiting{ 0 };
  loss_wait_started = &waiting;
  loss_fence_before_wait.store(VK_ERROR_UNKNOWN, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = lose_submitted_device;
  dispatch.wait_for_fences_ = observe_loss_wait;
  dispatch_reset const installed{ dispatch, *ctx };
  auto check_retirement = [&](auto work) -> void {
    stdexec::inplace_stop_source source;
    terminal_counts counts;
    auto op = stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
    stdexec::start(op);

    bool const waited = waiting.try_acquire_for(completion_timeout);
    bool const premature_completion = counts.completions_.load() != 0;
    source.request_stop();
    VkSemaphoreSignalInfo signal{};
    signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    signal.semaphore = gate;
    signal.value = release_value;
    auto const signaled = vkSignalSemaphore(ctx->device(), &signal);
    if (!counts.wait()) { std::terminate(); }
    auto const retired = [&]() -> VkResult {
      auto const guard = ctx->lock_queue();
      return vkQueueWaitIdle(ctx->queue());
    }();
    auto const event_result = vkGetEventStatus(ctx->device(), reached);
    vkDestroySemaphore(ctx->device(), gate, nullptr);
    vkDestroyEvent(ctx->device(), reached, nullptr);
    loss_wait_started = nullptr;

    CHECK(waited);
    CHECK(loss_fence_before_wait.load(std::memory_order_relaxed) == VK_NOT_READY);
    CHECK_FALSE(premature_completion);
    CHECK(signaled == VK_SUCCESS);
    CHECK(retired == VK_SUCCESS);
    CHECK(event_result == VK_EVENT_SET);
    CHECK(counts.errors_.load() == one_completion);
    CHECK(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
    CHECK(counts.exactly_one());
  };
  if (marker) {
    check_retirement(stdexec::schedule(ctx->get_scheduler()));
  } else {
    check_retirement(empty_recording(*ctx));
  }
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("standard sync_wait propagates the exact Vulkan execution error", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  injected_submit_result.store(VK_ERROR_OUT_OF_DEVICE_MEMORY, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  dispatch_reset const installed{ dispatch, *ctx };

  try {
    (void)stdexec::sync_wait(empty_recording(*ctx));
    FAIL("sync_wait should throw the sender error");
  } catch (vkexec::error const &failure) {
    CHECK(failure.code_ == vkexec::make_vk_error_code(VK_ERROR_OUT_OF_DEVICE_MEMORY));
  }
}
#endif

TEST_CASE("legacy submission report injected Vulkan errors", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();

  injected_submit_result.store(VK_ERROR_DEVICE_LOST, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  dispatch_reset const installed{ dispatch, *ctx };

  auto scope = recorded_command(*ctx);
  std::array<VkCommandBuffer, 1> const commands{ scope.cmd_ };
  auto const submitted = ctx->submit(vkexec::queue_submit{ .command_buffers_ = commands });
  REQUIRE_FALSE(submitted.has_value());
  REQUIRE(submitted.error().code_.value() == VK_ERROR_DEVICE_LOST);
}

TEST_CASE("record reports injected fence wait failure after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  VkResult injected = VK_ERROR_DEVICE_LOST;
  SECTION("device lost") { injected = VK_ERROR_DEVICE_LOST; }
  SECTION("host memory exhausted") { injected = VK_ERROR_OUT_OF_HOST_MEMORY; }
  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(injected, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_for_fences_ = fail_wait_once;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == injected);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("record reports injected fence status failure after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.get_fence_status_ = fail_fence_status;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());
}


TEST_CASE("concurrent record cancellation produces one completion per operation", "[vkexec][gpu][stress]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  int const iterations = environment_number("VKEXEC_GPU_STRESS_ITERATIONS", default_stress_iterations);
  std::uint32_t const seed = environment_number("VKEXEC_GPU_STRESS_SEED", default_stress_seed);
  std::barrier start{ stress_threads };
  std::atomic<int> passed{ 0 };
  std::array<std::thread, stress_threads> submitters;

  for (int index = 0; index < stress_threads; ++index) {
    submitters.at(static_cast<std::size_t>(index)) = std::thread([&, index]() -> void {
      std::uint32_t random = seed + static_cast<std::uint32_t>(index);
      start.arrive_and_wait();
      for (int iteration = 0; iteration < iterations; ++iteration) {
        random = random * random_multiplier + random_increment;
        std::atomic<int> recordings{ 0 };
        stdexec::inplace_stop_source source;
        terminal_counts counts;
        submit_gate gate;
        std::uint32_t const mode = random % cancellation_modes;
        auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([&](VkCommandBuffer) {
          recordings.fetch_add(1, std::memory_order_relaxed);
          if (mode == 1U) { thread_gate = &gate; }
        });
        auto operation =
          stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
        if (mode == 0U) { source.request_stop(); }
        stdexec::start(operation);
        if (mode == 1U) {
          bool const submitted = gate.submitted_.try_acquire_for(completion_timeout);
          source.request_stop();
          gate.release_.release();
          if (!submitted) { std::terminate(); }
        }
        if (!counts.wait()) { std::terminate(); }
        if (mode == 0U && (counts.stopped_.load() != one_completion || recordings.load() != 0)) { return; }
        if (mode == 1U && counts.stopped_.load() != one_completion) { return; }
        if (mode == 2U) {
          int const values_before_stop = counts.values_.load();
          source.request_stop();
          if (counts.values_.load() != values_before_stop || counts.completions_.load() != one_completion) { return; }
        }
        if (!counts.exactly_one() || counts.errors_.load() != 0) { return; }
        passed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto &submitter : submitters) { submitter.join(); }
  REQUIRE(passed.load() == stress_threads * iterations);
  auto retry = stdexec::sync_wait(empty_recording(*ctx));
  REQUIRE(retry.has_value());
}

// NOLINTEND(readability-function-cognitive-complexity)

#if VKEXEC_HAS_EXCEPTIONS
namespace {
std::atomic<bool> fail_completion_poll_once{ false };
std::atomic<std::binary_semaphore *> completion_fault_observed{ nullptr };

auto injected_completion_allocation_failure() -> bool
{
  if (!fail_completion_poll_once.exchange(false)) { return false; }
  if (auto *observed = completion_fault_observed.load()) { observed->release(); }
  return true;
}

}// namespace

TEST_CASE("record waits for GPU retirement after a worker allocation fault", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  VkEventCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent gate{ VK_NULL_HANDLE };
  REQUIRE(vkCreateEvent(ctx->device(), &info, nullptr, &gate) == VK_SUCCESS);
  std::binary_semaphore observed{ 0 };
  completion_fault_observed = &observed;
  fail_completion_poll_once = true;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.fail_completion_poll_ = injected_completion_allocation_failure;
  dispatch_reset const installed{ dispatch, *ctx };

  terminal_counts counts;
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([gate](VkCommandBuffer cmd) {
    vkCmdWaitEvents(cmd,
      1,
      &gate,
      VK_PIPELINE_STAGE_HOST_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0,
      nullptr,
      0,
      nullptr,
      0,
      nullptr);
  });
  auto op = stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = {} });
  stdexec::start(op);

  bool const fault_seen = observed.try_acquire_for(completion_timeout);
  bool const premature_completion = counts.completions_.load() != 0;
  VkResult const signaled = vkSetEvent(ctx->device(), gate);
  if (!counts.wait()) { std::terminate(); }
  vkDestroyEvent(ctx->device(), gate, nullptr);
  completion_fault_observed = nullptr;
  REQUIRE(fault_seen);
  REQUIRE_FALSE(premature_completion);
  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.exception_);
  REQUIRE_THROWS_AS(std::rethrow_exception(counts.exception_), std::bad_alloc);
  REQUIRE(counts.exactly_one());
}
#endif
