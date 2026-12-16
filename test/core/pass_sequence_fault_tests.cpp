#include "gpu_failure_test_support.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace {
VkQueue observed_queue{};
std::uint32_t observed_commands{};
std::atomic<int> sequence_submits{};
std::atomic<int> command_allocations{};
std::binary_semaphore *submission_accepted{};

struct submission_probe
{
  VkDevice device_;
  VkSemaphore input_;
  VkSemaphore output_;
  bool descriptors_match_{};
  VkResult retired_{ VK_NOT_READY };
};
submission_probe *probe{};
constexpr std::uint64_t external_wait_value = 5;
constexpr std::uint64_t external_signal_value = 11;

auto VKAPI_CALL submit_and_retire(VkQueue queue, std::uint32_t count, VkSubmitInfo2 const *submits, VkFence fence)
  -> VkResult
{
  auto const result = vkQueueSubmit2(queue, count, submits, fence);
  if (result != VK_SUCCESS || count != 2) { return result; }
  std::span const batches{ submits, count };
  auto const &commands = batches.front();
  auto const &retirement = batches.back();
  if (commands.waitSemaphoreInfoCount != 1 || commands.signalSemaphoreInfoCount != 1
      || retirement.signalSemaphoreInfoCount != 1) {
    return result;
  }
  auto const &external_wait = *commands.pWaitSemaphoreInfos;
  auto const &external_signal = *commands.pSignalSemaphoreInfos;
  auto const &internal = *retirement.pSignalSemaphoreInfos;
  probe->descriptors_match_ =
    commands.commandBufferInfoCount == 1 && external_wait.semaphore == probe->input_
    && external_wait.value == external_wait_value && external_wait.stageMask == VK_PIPELINE_STAGE_2_COPY_BIT
    && external_signal.semaphore == probe->output_ && external_signal.value == external_signal_value
    && external_signal.stageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT && retirement.commandBufferInfoCount == 0
    && internal.semaphore != probe->output_ && internal.semaphore != probe->input_
    && internal.stageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && fence == VK_NULL_HANDLE;
  VkSemaphoreWaitInfo const wait{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    .pNext = nullptr,
    .flags = 0,
    .semaphoreCount = 1,
    .pSemaphores = &internal.semaphore,
    .pValues = &internal.value };
  constexpr std::uint64_t timeout_ns = 2'000'000'000;
  // Force the GPU to finish before the host worker can register this job.
  probe->retired_ = vkWaitSemaphores(probe->device_, &wait, timeout_ns);
  return result;
}

auto VKAPI_CALL observe_allocation(VkDevice device, VkCommandBufferAllocateInfo const *info, VkCommandBuffer *commands)
  -> VkResult
{
  command_allocations.fetch_add(1, std::memory_order_relaxed);
  return vkAllocateCommandBuffers(device, info, commands);
}

auto VKAPI_CALL count_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo2 const *submits, VkFence fence)
  -> VkResult
{
  sequence_submits.fetch_add(1, std::memory_order_relaxed);
  auto const result = vkQueueSubmit2(queue, count, submits, fence);
  if (result == VK_SUCCESS && submission_accepted != nullptr) { submission_accepted->release(); }
  return result;
}
auto VKAPI_CALL observe_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo2 const *submits, VkFence fence)
  -> VkResult
{
  observed_queue = queue;
  observed_commands = count != 0 ? submits->commandBufferInfoCount : 0;
  return count_submit(queue, count, submits, fence);
}
}// namespace

namespace {
std::atomic<std::uint32_t> created_pool_family{ VK_QUEUE_FAMILY_IGNORED };

auto VKAPI_CALL observe_pool_family(VkDevice device,
  VkCommandPoolCreateInfo const *info,
  VkAllocationCallbacks const *allocator,
  VkCommandPool *pool) -> VkResult
{
  created_pool_family.store(info->queueFamilyIndex, std::memory_order_relaxed);
  return vkCreateCommandPool(device, info, allocator, pool);
}
}// namespace

TEST_CASE("native recording creates a command pool for the borrowed queue family", "[vkexec][pass][gpu]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch{};
  dispatch.create_command_pool_ = observe_pool_family;
  dispatch_reset const installed{ dispatch, *ctx };
  created_pool_family.store(VK_QUEUE_FAMILY_IGNORED, std::memory_order_relaxed);
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
  REQUIRE(stdexec::sync_wait(std::move(work)).has_value());
  CHECK(created_pool_family.load(std::memory_order_relaxed) == ctx->queue_family());
}

TEST_CASE("native recording connects lazily and fuses three callbacks in order", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  std::vector<int> order;
  sequence_submits.store(0, std::memory_order_relaxed);
  command_allocations.store(0, std::memory_order_relaxed);
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.allocate_command_buffers_ = observe_allocation;
  dispatch.queue_submit_ = observe_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  auto step = [&](int value) -> auto {
    return vkexec::record([&, value](VkCommandBuffer /*cmd*/) -> void { order.push_back(value); });
  };
  auto work = stdexec::schedule(ctx->get_scheduler()) | step(1) | step(2) | step(3);
  terminal_counts counts;
  stdexec::inplace_stop_source source;
  auto operation = stdexec::connect(work, recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  CHECK(order.empty());
  CHECK(command_allocations.load(std::memory_order_relaxed) == 0);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 0);
  stdexec::start(operation);
  REQUIRE(counts.wait());
  CHECK(counts.values_.load() == one_completion);
  CHECK(counts.exactly_one());
  CHECK(order == std::vector<int>{ 1, 2, 3 });
  CHECK(command_allocations.load(std::memory_order_relaxed) == 1);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 1);
  CHECK(observed_commands == 1);
  CHECK(observed_queue == ctx->queue());
}

TEST_CASE("when_all submits independent sequences separately", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  sequence_submits.store(0, std::memory_order_relaxed);
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = count_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  std::atomic<int> recorded{};
  auto make = [&]() -> auto {
    return stdexec::schedule(ctx->get_scheduler()) | vkexec::record([&](VkCommandBuffer /*cmd*/) -> void {
      for (int index = 0; index < 7; ++index) { recorded.fetch_add(1, std::memory_order_relaxed); }
    });
  };
  auto both = stdexec::when_all(make(), make());
  CHECK(recorded.load(std::memory_order_relaxed) == 0);
  auto result = stdexec::sync_wait(std::move(both));
  REQUIRE(result.has_value());
  CHECK(recorded.load(std::memory_order_relaxed) == 14);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 2);
}

TEST_CASE("configured fused batch keeps exact semaphore fields and observes early completion",
  "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore input{ ctx->device() };
  vkexec::test::vulkan_semaphore output{ ctx->device() };
  REQUIRE(input.signal(external_wait_value) == VK_SUCCESS);
  submission_probe state{ .device_ = ctx->device(), .input_ = input.get(), .output_ = output.get() };
  probe = &state;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = submit_and_retire;
  dispatch_reset const installed{ dispatch, *ctx };
  auto const record = [](VkCommandBuffer /*cmd*/) noexcept -> void {};
  auto work = [&]() {
    std::array const waits{ vkexec::semaphore_op{
      .semaphore = input.get(), .value = external_wait_value, .stage_mask = VK_PIPELINE_STAGE_2_COPY_BIT } };
    std::array const signals{ vkexec::semaphore_op{ .semaphore = output.get(),
      .value = external_signal_value,
      .stage_mask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT } };
    return stdexec::schedule(ctx->get_scheduler()) | vkexec::record(record, { .waits = waits, .signals = signals })
           | vkexec::record(record);
  }();
  auto result = stdexec::sync_wait(std::move(work));
  probe = nullptr;
  REQUIRE(result.has_value());
  CHECK(state.descriptors_match_);
  CHECK(state.retired_ == VK_SUCCESS);
  std::uint64_t signaled{};
  REQUIRE(vkGetSemaphoreCounterValue(ctx->device(), output.get(), &signaled) == VK_SUCCESS);
  CHECK(signaled == external_signal_value);
}

TEST_CASE("native recording waits for a timeline-blocked batch to retire", "[vkexec][gpu][sequence][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  std::array const waits{ vkexec::semaphore_op{
    .semaphore = gate.get(), .value = gate_open, .stage_mask = VK_PIPELINE_STAGE_2_COPY_BIT } };
  std::binary_semaphore accepted{ 0 };
  submission_accepted = &accepted;
  sequence_submits.store(0, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = observe_submit;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  bool cancel{};
  SECTION("value") {}
  SECTION("cancel after submission") { cancel = true; }
  std::thread::id recorded_on{};
  auto sender =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::record(
      [&](VkCommandBuffer /*cmd*/) noexcept -> void { recorded_on = std::this_thread::get_id(); }, { .waits = waits });
  auto operation =
    stdexec::connect(std::move(sender), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  bool const was_submitted = accepted.try_acquire_for(completion_timeout);
  if (cancel) { source.request_stop(); }
  bool const early = counts.wait(std::chrono::milliseconds(20));

  VkResult const signaled = gate.signal(gate_open);
  bool const completed = early || counts.wait();
  submission_accepted = nullptr;

  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(was_submitted);
  REQUIRE_FALSE(early);
  REQUIRE(completed);
  CHECK(recorded_on == vkexec::detail::context_access::host_agent_thread_id(*ctx));
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 1);
  CHECK(counts.stopped_.load() == static_cast<int>(cancel));
  CHECK(counts.values_.load() == static_cast<int>(!cancel));
  REQUIRE(counts.exactly_one());
}

TEST_CASE("standalone schedule submits a marker and waits behind outstanding queue work", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore gate{ ctx->device() };
  REQUIRE(submit_blocker(*ctx, gate.get()) == VK_SUCCESS);

  std::binary_semaphore accepted{ 0 };
  submission_accepted = &accepted;
  sequence_submits.store(0, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = observe_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts counts;
  auto operation =
    stdexec::connect(stdexec::schedule(ctx->get_scheduler()), recording_receiver{ .counts_ = &counts, .token_ = {} });
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 0);
  stdexec::start(operation);
  bool const was_submitted = accepted.try_acquire_for(completion_timeout);
  bool const early = counts.wait(std::chrono::milliseconds(20));
  VkResult const signaled = gate.signal(gate_open);
  bool const completed = early || counts.wait();
  submission_accepted = nullptr;

  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE(was_submitted);
  REQUIRE_FALSE(early);
  REQUIRE(completed);
  CHECK(counts.values_.load() == one_completion);
  CHECK(counts.exactly_one());
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 1);
  CHECK(observed_commands == 0);
  CHECK(observed_queue == ctx->queue());
}

TEST_CASE("then runs after the first native submission and before the next record", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  VkEventCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent gpu_progress{ VK_NULL_HANDLE };
  REQUIRE(vkCreateEvent(ctx->device(), &info, nullptr, &gpu_progress) == VK_SUCCESS);
  sequence_submits.store(0, std::memory_order_relaxed);
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = count_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  bool observed_gpu_progress{};
  bool second_record_after_host{};
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([gpu_progress](VkCommandBuffer cmd) -> void {
    vkCmdSetEvent(cmd, gpu_progress, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  }) | stdexec::then([&]() noexcept -> void {
    observed_gpu_progress = vkGetEventStatus(ctx->device(), gpu_progress) == VK_EVENT_SET
                            && sequence_submits.load(std::memory_order_relaxed) == 1;
  }) | vkexec::record([&](VkCommandBuffer /*cmd*/) -> void { second_record_after_host = observed_gpu_progress; });
  auto const completed = stdexec::sync_wait(std::move(work));
  vkDestroyEvent(ctx->device(), gpu_progress, nullptr);
  REQUIRE(completed.has_value());
  CHECK(second_record_after_host);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 2);
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("throwing native recording reports the original exception without submitting", "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  sequence_submits.store(0, std::memory_order_relaxed);
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = count_submit;
  dispatch_reset const installed{ dispatch, *ctx };
  bool later_record{};
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer cmd) -> void {
    vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
      0,
      0,
      nullptr,
      0,
      nullptr,
      0,
      nullptr);
  }) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void { throw std::runtime_error("record threw"); })
              | vkexec::record([&](VkCommandBuffer /*cmd*/) -> void { later_record = true; });
  CHECK_THROWS_AS(stdexec::sync_wait(std::move(work)), std::runtime_error);
  CHECK_FALSE(later_record);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 0);
}
#endif

TEST_CASE("sequence reports submission and timeline errors once", "[vkexec][gpu][failure][sequence]")
{
  auto ctx = vkexec::test::require_context();
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  SECTION("submit")
  {
    injected_submit_result.store(VK_ERROR_OUT_OF_HOST_MEMORY);
    dispatch.queue_submit_ = failing_submit;
  }
  SECTION("timeline")
  {
    wait_failures.store(0);
    injected_wait_result.store(VK_ERROR_OUT_OF_HOST_MEMORY);
    dispatch.wait_semaphores_ = fail_wait_once;
  }
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts counts;
  stdexec::inplace_stop_source source;
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer) {});
  auto operation =
    stdexec::connect(std::move(work), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  CHECK(counts.errors_.load() == 1);
  CHECK(counts.exactly_one());
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("sequence allocation failure before submission completes once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.fail_enqueue_ = fail_enqueue;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect((stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer) {})),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.exception_);
  REQUIRE_THROWS_AS(std::rethrow_exception(counts.exception_), std::bad_alloc);
  REQUIRE(counts.exactly_one());
}
#endif
