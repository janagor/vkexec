#include "gpu_failure_test_support.hpp"

#include <vkexec/barrier.hpp>

#include <atomic>
#include <chrono>
#include <semaphore>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace {
std::vector<int> *record_order{};
VkQueue observed_queue{};
std::uint32_t observed_commands{};
std::atomic<int> sequence_submits{};
std::atomic<int> explicit_barriers{};
std::binary_semaphore *submission_accepted{};

auto count_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo const *submits, VkFence fence) -> VkResult
{
  sequence_submits.fetch_add(1, std::memory_order_relaxed);
  auto const result = vkQueueSubmit(queue, count, submits, fence);
  if (result == VK_SUCCESS && submission_accepted != nullptr) { submission_accepted->release(); }
  return result;
}
auto observe_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo const *submits, VkFence fence) -> VkResult
{
  observed_queue = queue;
  observed_commands = count == 1 ? submits->commandBufferCount : 0;
  return count_submit(queue, count, submits, fence);
}
auto observe_barrier(VkCommandBuffer cmd,
  VkPipelineStageFlags src,
  VkPipelineStageFlags dst,
  VkDependencyFlags flags,
  std::uint32_t mc,
  VkMemoryBarrier const *m,
  std::uint32_t bc,
  VkBufferMemoryBarrier const *b,
  std::uint32_t ic,
  VkImageMemoryBarrier const *i) -> void
{
  explicit_barriers.fetch_add(1, std::memory_order_relaxed);
  record_order->push_back(9);
  vkCmdPipelineBarrier(cmd, src, dst, flags, mc, m, bc, b, ic, i);
}
}// namespace

TEST_CASE("ordered sequence records three passes and exactly one requested barrier in one submission",
  "[vkexec][gpu][sequence]")
{
  auto ctx = vkexec::test::require_context();
  std::vector<int> order;
  record_order = &order;
  sequence_submits.store(0, std::memory_order_relaxed);
  explicit_barriers.store(0, std::memory_order_relaxed);
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = observe_submit;
  dispatch.cmd_pipeline_barrier_ = observe_barrier;
  dispatch_reset const installed{ dispatch, *ctx };
  auto step = [&](int value) { return vkexec::custom_pass([&, value](VkCommandBuffer) { order.push_back(value); }); };
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::on_queue(ctx->compute_queue_ref()) | step(1)
              | vkexec::barrier::compute_to_compute() | step(2) | step(3);
  CHECK(order.empty());
  auto result = vkexec::test::sync_wait_sender(std::move(work));
  REQUIRE(vkexec::test::sync_wait_completed(result));
  CHECK(order == std::vector<int>{ 1, 9, 2, 3 });
  CHECK(explicit_barriers.load(std::memory_order_relaxed) == 1);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 1);
  CHECK(observed_commands == 1);
  CHECK(observed_queue == ctx->compute_queue());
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
  auto make = [&] {
    return stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([&](VkCommandBuffer) {
      for (int index = 0; index < 7; ++index) { recorded.fetch_add(1, std::memory_order_relaxed); }
    });
  };
  auto both = stdexec::when_all(make(), make());
  CHECK(recorded.load(std::memory_order_relaxed) == 0);
  auto result = vkexec::test::sync_wait_sender(std::move(both));
  REQUIRE(vkexec::test::sync_wait_completed(result));
  CHECK(recorded.load(std::memory_order_relaxed) == 14);
  CHECK(sequence_submits.load(std::memory_order_relaxed) == 2);
}

TEST_CASE("sequence cancellation waits for event-blocked GPU retirement", "[vkexec][gpu][sequence][failure]")
{
  auto ctx = vkexec::test::require_context();

  VkEventCreateInfo event_info{};
  event_info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  VkEvent gate{ VK_NULL_HANDLE };
  REQUIRE(vkCreateEvent(ctx->device(), &event_info, nullptr, &gate) == VK_SUCCESS);

  std::binary_semaphore accepted{ 0 };
  submission_accepted = &accepted;
  sequence_submits.store(0, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = observe_submit;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect((stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([&](VkCommandBuffer cmd) {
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
    })),
      recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(accepted.try_acquire_for(std::chrono::seconds(5)));
  source.request_stop();
  bool const completed_while_blocked = counts.completions_.load(std::memory_order_acquire) != 0;

  VkResult const signaled = vkSetEvent(ctx->device(), gate);
  bool const completed = counts.wait();
  submission_accepted = nullptr;
  vkDestroyEvent(ctx->device(), gate, nullptr);

  REQUIRE(signaled == VK_SUCCESS);
  REQUIRE_FALSE(completed_while_blocked);
  REQUIRE(completed);
  REQUIRE(counts.stopped_.load() == one_completion);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("sequence reports submission and fence errors once", "[vkexec][gpu][failure][sequence]")
{
  auto ctx = vkexec::test::require_context();
  submission_accepted = nullptr;
  vkexec::detail::test_vulkan_dispatch dispatch;
  SECTION("submit")
  {
    injected_submit_result.store(VK_ERROR_OUT_OF_HOST_MEMORY);
    dispatch.queue_submit_ = failing_submit;
  }
  SECTION("fence")
  {
    wait_failures.store(0);
    injected_wait_result.store(VK_ERROR_OUT_OF_HOST_MEMORY);
    dispatch.wait_for_fences_ = fail_wait_once;
  }
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts counts;
  stdexec::inplace_stop_source source;
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([](VkCommandBuffer) {});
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
  auto operation =
    stdexec::connect((stdexec::schedule(ctx->get_scheduler()) | vkexec::custom_pass([](VkCommandBuffer) {})),
      recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == static_cast<int>(vkexec::errc::unexpected_exception));
  REQUIRE(counts.exactly_one());
}
#endif
