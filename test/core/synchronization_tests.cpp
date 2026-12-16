#include "test_helpers.hpp"
#include "vulkan_semaphore.hpp"

#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec/submission_options.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstdint>
#include <utility>

namespace {

auto no_commands(VkCommandBuffer /*cmd*/) noexcept -> void {}

template<class Sender, class Closure>
concept can_adapt =
  requires(Sender &&sender, Closure &&closure) { std::forward<Sender>(sender) | std::forward<Closure>(closure); };

using marker = decltype(stdexec::schedule(std::declval<vkexec::scheduler>()));
using plain_record = decltype(vkexec::record(no_commands));
using configured_record = decltype(vkexec::record(no_commands, {}));
using plain_batch = decltype(std::declval<marker>() | std::declval<plain_record>());
using configured_batch = decltype(std::declval<marker>() | std::declval<configured_record>());
using lowered_batch = decltype(stdexec::transform_sender(std::declval<plain_batch>(), stdexec::env<>{}));

static_assert(can_adapt<marker, configured_record>);
static_assert(can_adapt<configured_batch, plain_record>);
static_assert(!can_adapt<plain_batch, configured_record>);
static_assert(!can_adapt<configured_batch, configured_record>);
static_assert(!can_adapt<lowered_batch, configured_record>);

}// namespace

TEST_CASE("native recording submits binary signals and waits without taking ownership", "[vkexec][gpu][sync]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore const binary{ ctx->device(), VK_SEMAPHORE_TYPE_BINARY };
  auto const opts = std::array{ vkexec::semaphore_op{
    .semaphore = binary.get(), .value = 0, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
  auto const sched = ctx->get_scheduler();
  auto const producer = stdexec::schedule(sched) | vkexec::record(no_commands, { .signals = opts });
  auto const consumer = stdexec::schedule(sched) | vkexec::record(no_commands, { .waits = opts });
  // Repeat with the same binary semaphore. The prior wait must retire before
  // the next signal can legally be submitted.
  REQUIRE(stdexec::sync_wait(producer).has_value());
  REQUIRE(stdexec::sync_wait(consumer).has_value());
  REQUIRE(stdexec::sync_wait(producer).has_value());
  REQUIRE(stdexec::sync_wait(consumer).has_value());
}

TEST_CASE("record owns semaphore descriptors through closure and sender copies", "[vkexec][gpu][sync]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::test::vulkan_semaphore const input{ ctx->device() };
  vkexec::test::vulkan_semaphore const output{ ctx->device() };
  constexpr std::uint64_t wait_value = 5;
  constexpr std::uint64_t signal_value = 17;
  REQUIRE(input.signal(wait_value) == VK_SUCCESS);

  auto const closure = [&]() -> configured_record {
    std::array waits{ vkexec::semaphore_op{
      .semaphore = input.get(), .value = wait_value, .stage_mask = VK_PIPELINE_STAGE_2_COPY_BIT } };
    std::array signals{ vkexec::semaphore_op{
      .semaphore = output.get(), .value = signal_value, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
    auto record = vkexec::record(no_commands, { .waits = waits, .signals = signals });
    waits.front().semaphore = VK_NULL_HANDLE;
    signals.front().semaphore = VK_NULL_HANDLE;
    return record;
  }();
  auto const work = stdexec::schedule(ctx->get_scheduler()) | closure | vkexec::record(no_commands);
  REQUIRE(stdexec::sync_wait(work).has_value());
  std::uint64_t external_value{};
  REQUIRE(vkGetSemaphoreCounterValue(ctx->device(), output.get(), &external_value) == VK_SUCCESS);
  CHECK(external_value == signal_value);
}

TEST_CASE("distinct queues compose through an external timeline semaphore", "[vkexec][gpu][sync]")
{
  auto device = vkexec::test::require_device({ .additional_queue_ = true });
  auto const first = device.queue();
  auto const second = device.second_queue();
  if (second.queue_ == VK_NULL_HANDLE) { SKIP("no second command-capable Vulkan queue"); }
  vkexec::queue_context producer{ device.device(), first.queue_, first.family_ };
  vkexec::queue_context consumer{ device.device(), second.queue_, second.family_ };
  vkexec::test::vulkan_semaphore const external{ device.device() };
  constexpr std::uint64_t produced_value = 3;
  constexpr std::uint64_t consumed_value = 9;
  std::array const waits{ vkexec::semaphore_op{
    .semaphore = external.get(), .value = produced_value, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
  std::array const signals{ vkexec::semaphore_op{
    .semaphore = external.get(), .value = consumed_value, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };

  auto const join = stdexec::when_all(
    stdexec::schedule(consumer.get_scheduler()) | vkexec::record(no_commands, { .waits = waits, .signals = signals }),
    stdexec::schedule(producer.get_scheduler()) | vkexec::record(no_commands, { .signals = waits }));
  REQUIRE(stdexec::sync_wait(join).has_value());
  std::uint64_t counter{};
  REQUIRE(vkGetSemaphoreCounterValue(device.device(), external.get(), &counter) == VK_SUCCESS);
  CHECK(counter == consumed_value);
}
