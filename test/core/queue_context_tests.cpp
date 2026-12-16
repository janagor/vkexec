#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>
#include <vkexec/detail/config.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vkexec/scheduler.hpp>
#include <vulkan/vulkan_core.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

TEST_CASE("queue context releases its runtime and leaves the borrowed queue usable", "[vkexec][scheduler][gpu]")
{
  auto device = vkexec::test::require_device();
  auto const queue = device.queue();
  {
    vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
    REQUIRE(ctx.device() == device.device());
    REQUIRE(ctx.queue() == queue.queue_);
    REQUIRE(ctx.queue_family() == queue.family_);
    REQUIRE(ctx.get_scheduler() == ctx.get_scheduler());
    auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
    REQUIRE(stdexec::sync_wait(work).has_value());
  }

  VkFenceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  REQUIRE(vkCreateFence(device.device(), &info, nullptr, &fence) == VK_SUCCESS);
  VkResult const submitted = vkQueueSubmit(queue.queue_, 0, nullptr, fence);
  VkResult const waited =
    submitted == VK_SUCCESS ? vkWaitForFences(device.device(), 1, &fence, VK_TRUE, UINT64_MAX) : submitted;
  vkDestroyFence(device.device(), fence, nullptr);
  CHECK(submitted == VK_SUCCESS);
  CHECK(waited == VK_SUCCESS);
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("queue context rejects null device and queue before starting workers", "[vkexec][scheduler]")
{ REQUIRE_THROWS_AS((vkexec::queue_context{ VK_NULL_HANDLE, VK_NULL_HANDLE, 0 }), std::invalid_argument); }
#endif

TEST_CASE("two queues from one device support independent recording and explicit transitions",
  "[vkexec][scheduler][gpu]")
{
  auto device = vkexec::test::require_device({ .additional_queue_ = true });
  auto const queue_a = device.queue();
  auto const queue_b = device.second_queue();
  if (queue_b.queue_ == VK_NULL_HANDLE) { SKIP("no second command-capable Vulkan queue"); }
  REQUIRE(queue_a.queue_ != queue_b.queue_);
  vkexec::queue_context first{ device.device(), queue_a.queue_, queue_a.family_ };
  vkexec::queue_context second{ device.device(), queue_b.queue_, queue_b.family_ };
  REQUIRE(first.get_scheduler() != second.get_scheduler());
  {
    // Holding one queue's host lock must leave the other queue usable.
    auto const lock = second.lock_queue();
    auto work = stdexec::schedule(first.get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {});
    REQUIRE(stdexec::sync_wait(work).has_value());
  }
  bool first_retired = false;
  bool second_recorded = false;
  auto work = stdexec::schedule(first.get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) -> void {})
              | stdexec::let_value([&]() -> auto {
                  first_retired = true;
                  return stdexec::schedule(second.get_scheduler())
                         | vkexec::record([&](VkCommandBuffer /*cmd*/) -> void { second_recorded = first_retired; });
                });
  REQUIRE(stdexec::sync_wait(work).has_value());
  CHECK(second_recorded);
}

TEST_CASE("destroying one queue context does not wait for another queue", "[vkexec][scheduler][gpu]")
{
  constexpr auto teardown_timeout = std::chrono::seconds{ 2 };
  auto device = vkexec::test::require_device({ .additional_queue_ = true });
  auto const queue_a = device.queue();
  auto const queue_b = device.second_queue();
  if (queue_b.queue_ == VK_NULL_HANDLE) { SKIP("no second command-capable Vulkan queue"); }
  auto ctx = std::make_unique<vkexec::queue_context>(device.device(), queue_a.queue_, queue_a.family_);
  REQUIRE(stdexec::sync_wait(stdexec::schedule(ctx->get_scheduler())).has_value());

  VkSemaphoreTypeCreateInfo type{};
  type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  create_info.pNext = &type;
  VkSemaphore gate = VK_NULL_HANDLE;
  REQUIRE(vkCreateSemaphore(device.device(), &create_info, nullptr, &gate) == VK_SUCCESS);

  constexpr std::uint64_t release_value = 1;
  VkTimelineSemaphoreSubmitInfo timeline{};
  timeline.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  timeline.waitSemaphoreValueCount = 1;
  timeline.pWaitSemaphoreValues = &release_value;
  VkPipelineStageFlags const wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo submission{};
  submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submission.pNext = &timeline;
  submission.waitSemaphoreCount = 1;
  submission.pWaitSemaphores = &gate;
  submission.pWaitDstStageMask = &wait_stage;

  auto const submitted = vkQueueSubmit(queue_b.queue_, 1, &submission, VK_NULL_HANDLE);
  if (submitted != VK_SUCCESS) { vkDestroySemaphore(device.device(), gate, nullptr); }
  REQUIRE(submitted == VK_SUCCESS);
  std::promise<void> destroyed;
  auto finished = destroyed.get_future();
  std::jthread const teardown([ctx = std::move(ctx), &destroyed]() mutable -> void {
    ctx.reset();
    destroyed.set_value();
  });
  auto const completion_before_signaling = finished.wait_for(teardown_timeout);

  VkSemaphoreSignalInfo signal{};
  signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
  signal.semaphore = gate;
  signal.value = release_value;
  auto const signaled = vkSignalSemaphore(device.device(), &signal);
  auto const waited = vkQueueWaitIdle(queue_b.queue_);
  vkDestroySemaphore(device.device(), gate, nullptr);
  CHECK(signaled == VK_SUCCESS);
  CHECK(waited == VK_SUCCESS);
  CHECK(completion_before_signaling == std::future_status::ready);
}
