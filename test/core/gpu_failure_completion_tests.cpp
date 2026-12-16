// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "gpu_failure_test_support.hpp"

namespace {
std::binary_semaphore *loss_wait_started{};
std::atomic<bool> loss_timeline_pending{};

auto VKAPI_CALL lose_submitted_device(VkQueue queue,
  std::uint32_t count,
  VkSubmitInfo2 const *submissions,
  VkFence fence) -> VkResult
{
  auto const result = vkQueueSubmit2(queue, count, submissions, fence);
  return result == VK_SUCCESS ? VK_ERROR_DEVICE_LOST : result;
}

auto VKAPI_CALL observe_loss_wait(VkDevice device, VkSemaphoreWaitInfo const *info, std::uint64_t timeout) -> VkResult
{
  if (auto *started = std::exchange(loss_wait_started, nullptr)) {
    std::uint64_t value{};
    auto const result = vkGetSemaphoreCounterValue(device, *info->pSemaphores, &value);
    loss_timeline_pending.store(result == VK_SUCCESS && value < *info->pValues, std::memory_order_relaxed);
    started->release();
  }
  return vkWaitSemaphores(device, info, timeout);
}
}// namespace

TEST_CASE("record reports injected queue submission failure once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  injected_submit_result.store(VK_ERROR_OUT_OF_HOST_MEMORY, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  {
    dispatch_reset const installed{ dispatch, *ctx };

    terminal_counts counts;
    auto operation = stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &counts, .token_ = {} });
    stdexec::start(operation);
    REQUIRE(counts.wait());
    REQUIRE(counts.errors_.load() == one_completion);
    REQUIRE(counts.error_code_.load() == VK_ERROR_OUT_OF_HOST_MEMORY);
    REQUIRE(counts.exactly_one());
  }
  // A recoverable submit failure must not leave a pending unsignaled value.
  REQUIRE(stdexec::sync_wait(empty_recording(*ctx)).has_value());
}

TEST_CASE("submit loss waits for GPU retirement before delivering the original error", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  bool marker{};
  SECTION("native recording") { marker = false; }
  SECTION("queue marker") { marker = true; }

  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  REQUIRE(submit_blocker(*ctx, gate.get()) == VK_SUCCESS);
  std::binary_semaphore waiting{ 0 };
  loss_wait_started = &waiting;
  loss_timeline_pending.store(false, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = lose_submitted_device;
  dispatch.wait_semaphores_ = observe_loss_wait;
  dispatch_reset const installed{ dispatch, *ctx };
  auto check_retirement = [&](auto work) -> void {
    stdexec::inplace_stop_source source;
    terminal_counts counts;
    auto op = stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
    stdexec::start(op);

    bool const waited = waiting.try_acquire_for(completion_timeout);
    bool const premature_completion = counts.completions_.load() != 0;
    source.request_stop();
    auto const signaled = gate.signal(gate_open);
    if (!counts.wait()) { std::terminate(); }
    loss_wait_started = nullptr;

    CHECK(waited);
    CHECK(loss_timeline_pending.load(std::memory_order_relaxed));
    CHECK_FALSE(premature_completion);
    CHECK(signaled == VK_SUCCESS);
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

namespace {
struct destroying_receiver
{
  using receiver_concept = stdexec::receiver_t;
  vkexec::detail::host_task_fn complete_;
  terminal_counts *counts_;

  auto set_value() && noexcept -> void { complete(counts_->values_); }
  auto set_error(vkexec::error /*error*/) && noexcept -> void { complete(counts_->errors_); }
#if VKEXEC_HAS_EXCEPTIONS
  auto set_error(std::exception_ptr /*exception*/) && noexcept -> void { complete(counts_->errors_); }
#endif
  auto set_stopped() && noexcept -> void { complete(counts_->stopped_); }

  auto complete(std::atomic<int> &terminal) noexcept -> void
  {
    auto action = std::move(complete_);
    auto *counts = counts_;
    action();
    counts->signal(terminal);
  }
};
}// namespace

TEST_CASE("a receiver may destroy its operation and start another one", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  bool wait_error{};
  SECTION("successful value on the host agent") {}
  SECTION("retirement error on the completion worker") { wait_error = true; }
  vkexec::detail::test_vulkan_dispatch dispatch;
  if (wait_error) {
    wait_failures = 0;
    injected_wait_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    dispatch.wait_semaphores_ = fail_wait_once;
  }
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts first_counts;
  terminal_counts next_counts;
  auto next = stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &next_counts, .token_ = {} });
  auto first = empty_recording(*ctx);
  using operation = stdexec::connect_result_t<decltype(first), destroying_receiver>;
  std::unique_ptr<operation> owned;
  // The operation state is immovable. Direct construction guarantees elision.
  owned.reset(new operation(stdexec::connect(std::move(first),
    destroying_receiver{ .complete_ = [&]() noexcept -> void {
                          owned.reset();
                          auto const lock = ctx->lock_queue();
                          stdexec::start(next);
                        },
      .counts_ = &first_counts })));
  stdexec::start(*owned);
  REQUIRE(first_counts.wait());
  REQUIRE(next_counts.wait());
  CHECK(owned == nullptr);
  CHECK(first_counts.values_.load() == static_cast<int>(!wait_error));
  CHECK(first_counts.errors_.load() == static_cast<int>(wait_error));
  CHECK(first_counts.exactly_one());
  CHECK(next_counts.values_.load() == one_completion);
  CHECK(next_counts.exactly_one());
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

TEST_CASE("record reports injected timeline wait failure after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  VkResult injected = VK_ERROR_DEVICE_LOST;
  SECTION("device lost") { injected = VK_ERROR_DEVICE_LOST; }
  SECTION("host memory exhausted") { injected = VK_ERROR_OUT_OF_HOST_MEMORY; }
  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(injected, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_semaphores_ = fail_wait_once;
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

namespace {
std::binary_semaphore *release_loss{};
std::atomic<bool> first_device_loss{};

auto VKAPI_CALL lose_completion_device(VkDevice device, VkSemaphoreWaitInfo const *info, std::uint64_t timeout)
  -> VkResult
{
  if (first_device_loss.exchange(false, std::memory_order_relaxed)) {
    release_loss->acquire();
    return VK_ERROR_DEVICE_LOST;
  }
  return vkWaitSemaphores(device, info, timeout);
}

std::atomic<std::uint64_t> last_submitted_value{};
std::atomic<bool> ordered_values{};
auto VKAPI_CALL ordered_checkpoint_submit(VkQueue queue,
  std::uint32_t count,
  VkSubmitInfo2 const *submits,
  VkFence fence) -> VkResult
{
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic) -- Vulkan array and count
  auto const value = submits[count - 1].pSignalSemaphoreInfos->value;
  if (last_submitted_value.exchange(value, std::memory_order_relaxed) + 1 != value) {
    ordered_values.store(false, std::memory_order_relaxed);
  }
  return checkpoint_submit(queue, count, submits, fence);
}
}// namespace

TEST_CASE("completion device loss fails all pending submissions after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  std::binary_semaphore release{ 0 };
  release_loss = &release;
  first_device_loss = true;

  submit_gate submissions;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  dispatch.wait_semaphores_ = lose_completion_device;
  gate_reset const active{ submissions };
  dispatch_reset const installed{ dispatch, *ctx };

  terminal_counts first_counts;
  terminal_counts second_counts;
  auto first =
    stdexec::connect(wait_recording(*ctx, gate.get()), recording_receiver{ .counts_ = &first_counts, .token_ = {} });
  auto second = stdexec::connect(empty_recording(*ctx), recording_receiver{ .counts_ = &second_counts, .token_ = {} });
  stdexec::start(first);
  bool const first_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
  submissions.release_.release();
  stdexec::start(second);
  bool const second_submitted = submissions.submitted_.try_acquire_for(completion_timeout);
  submissions.release_.release();
  release.release();

  auto const signaled = gate.signal(gate_open);
  bool const first_completed = first_counts.wait();
  bool const second_completed = second_counts.wait();
  release_loss = nullptr;
  REQUIRE(first_submitted);
  REQUIRE(second_submitted);
  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(first_completed);
  REQUIRE(second_completed);
  CHECK(first_counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  CHECK(second_counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  CHECK(first_counts.exactly_one());
  CHECK(second_counts.exactly_one());
}

TEST_CASE("concurrent record cancellation produces one completion per operation", "[vkexec][gpu][stress]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = ordered_checkpoint_submit;
  last_submitted_value = 0;
  ordered_values = true;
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
  CHECK(ordered_values.load(std::memory_order_relaxed));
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
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  std::binary_semaphore observed{ 0 };
  completion_fault_observed = &observed;
  fail_completion_poll_once = true;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.fail_completion_poll_ = injected_completion_allocation_failure;
  dispatch_reset const installed{ dispatch, *ctx };

  terminal_counts counts;
  auto work = wait_recording(*ctx, gate.get());
  auto op = stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = {} });
  stdexec::start(op);

  bool const fault_seen = observed.try_acquire_for(completion_timeout);
  bool const premature_completion = counts.completions_.load() != 0;
  VkResult const signaled = gate.signal(gate_open);
  if (!counts.wait()) { std::terminate(); }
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
