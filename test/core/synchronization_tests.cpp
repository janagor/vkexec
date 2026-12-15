// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>

#include <vkexec/detail/submission.hpp>
#include <vkexec/queue_submit.hpp>

#include <vulkan/vulkan_core.h>

#include <array>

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

TEST_CASE("legacy submission preserves binary semaphore waits and signals", "[vkexec][sync]")
{
  std::array<VkCommandBuffer, 1> const commands{ VK_NULL_HANDLE };
  std::array<vkexec::semaphore_submit, 1> const waits{ vkexec::semaphore_submit{
    .stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT } };
  std::array<vkexec::semaphore_submit, 1> const signals{ vkexec::semaphore_submit{} };
  vkexec::queue_submit const request{ .command_buffers_ = commands, .waits_ = waits, .signals_ = signals };

  auto lowered = vkexec::detail::lower_legacy_submit(request);
  REQUIRE(lowered);
  auto const view = lowered->make_submit_info(request);
  REQUIRE(view.submit_.pNext == nullptr);
  REQUIRE(view.submit_.sType == VK_STRUCTURE_TYPE_SUBMIT_INFO);
  REQUIRE(lowered->wait_stages_.at(0) == (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
  REQUIRE(view.submit_.waitSemaphoreCount == 1);
  REQUIRE(view.submit_.pWaitDstStageMask == lowered->wait_stages_.data());
  REQUIRE(view.submit_.pWaitSemaphores == lowered->wait_semaphores_.data());
  REQUIRE(view.submit_.signalSemaphoreCount == 1);
  REQUIRE(view.submit_.pSignalSemaphores == lowered->signal_semaphores_.data());
  REQUIRE(view.submit_.commandBufferCount == 1);
  REQUIRE(view.submit_.pCommandBuffers == commands.data());
}

// NOLINTEND(readability-function-cognitive-complexity)
