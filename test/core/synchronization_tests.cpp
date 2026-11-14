// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>

#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/submission.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/device_capabilities.hpp>
#include <vkexec/queue_submit.hpp>

#include <vulkan/vulkan_core.h>

#include <array>
#include <atomic>
#include <mutex>
#include <thread>

TEST_CASE("object synchronization shares state for aliased handles", "[vkexec][sync]")
{
  vkexec::detail::object_synchronization_registry<int, vkexec::detail::queue_synchronization_state> registry;
  auto first = registry.state(1);
  auto alias = registry.state(1);
  auto independent = registry.state(2);
  REQUIRE(first == alias);
  REQUIRE(first != independent);
}

TEST_CASE("object synchronization blocks one handle without blocking another", "[vkexec][sync]")
{
  vkexec::detail::object_synchronization_registry<int> registry;
  auto held = registry.state(1);
  std::unique_lock const lock(*held);
  std::atomic<bool> same_acquired{ true };
  std::atomic<bool> other_acquired{ false };
  std::thread same([&]() -> void {
    std::unique_lock const attempt(*registry.state(1), std::try_to_lock);
    same_acquired.store(attempt.owns_lock());
  });
  std::thread other([&]() -> void {
    std::unique_lock const attempt(*registry.state(2), std::try_to_lock);
    other_acquired.store(attempt.owns_lock());
  });
  same.join();
  other.join();
  REQUIRE_FALSE(same_acquired.load());
  REQUIRE(other_acquired.load());
}

TEST_CASE("empty barrier stages use top or bottom of pipe only with empty access", "[vkexec][sync]")
{
  using vkexec::detail::legacy_scope_stage;
  REQUIRE(legacy_scope_stage(0, 0, true).value() == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
  REQUIRE(legacy_scope_stage(0, 0, false).value() == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  REQUIRE_FALSE(legacy_scope_stage(0, VK_ACCESS_SHADER_READ_BIT, true));
  REQUIRE_FALSE(vkexec::detail::validate_scope(0, VK_ACCESS_SHADER_READ_BIT));
}

TEST_CASE("legacy submission validates wait and signal stages", "[vkexec][sync]")
{
  REQUIRE(vkexec::semaphore_submit{}.stage_ == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  REQUIRE(vkexec::detail::legacy_wait_stage(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT).value()
          == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  REQUIRE(vkexec::detail::legacy_wait_stage(VK_PIPELINE_STAGE_TRANSFER_BIT).value() == VK_PIPELINE_STAGE_TRANSFER_BIT);
  REQUIRE_FALSE(vkexec::detail::legacy_wait_stage(0));
  REQUIRE_FALSE(vkexec::detail::legacy_wait_stage(VK_PIPELINE_STAGE_HOST_BIT));
  REQUIRE(vkexec::detail::legacy_signal_stage(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT));
  REQUIRE_FALSE(vkexec::detail::legacy_signal_stage(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
}

TEST_CASE("legacy submission attaches timeline values only when supported", "[vkexec][sync]")
{
  std::array<VkCommandBuffer, 1> const commands{ VK_NULL_HANDLE };
  std::array<vkexec::semaphore_submit, 1> const waits{ vkexec::semaphore_submit{
    .value_ = 17, .stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT } };
  std::array<vkexec::semaphore_submit, 1> const signals{ vkexec::semaphore_submit{ .value_ = 23 } };
  vkexec::queue_submit const request{ .command_buffers_ = commands, .waits_ = waits, .signals_ = signals };

  auto binary_only = vkexec::detail::lower_legacy_submit(request, false);
  REQUIRE(binary_only);
  auto const binary_view = binary_only->make_submit_info(request);
  REQUIRE(binary_view.submit_.pNext == nullptr);
  REQUIRE(binary_only->wait_stages_.at(0) == (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
  REQUIRE(binary_view.submit_.pWaitDstStageMask == binary_only->wait_stages_.data());
  REQUIRE(binary_view.submit_.pWaitSemaphores != nullptr);

  auto timeline_enabled = vkexec::detail::lower_legacy_submit(request, true);
  REQUIRE(timeline_enabled);
  auto const view = timeline_enabled->make_submit_info(request);
  REQUIRE(view.submit_.pNext == &view.timeline_);
  REQUIRE(view.timeline_.waitSemaphoreValueCount == 1);
  REQUIRE(timeline_enabled->wait_values_.at(0) == 17);
  REQUIRE(view.timeline_.pWaitSemaphoreValues == timeline_enabled->wait_values_.data());
  REQUIRE(view.timeline_.signalSemaphoreValueCount == 1);
  REQUIRE(view.timeline_.pSignalSemaphoreValues == timeline_enabled->signal_values_.data());
  REQUIRE(view.timeline_.pSignalSemaphoreValues[0] == 23);
  REQUIRE(view.submit_.commandBufferCount == 1);
  REQUIRE(view.submit_.pCommandBuffers == commands.data());
}

// NOLINTEND(readability-function-cognitive-complexity)
