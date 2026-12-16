#ifndef VKEXEC_TEST_NATIVE_BARRIERS_HPP
#define VKEXEC_TEST_NATIVE_BARRIERS_HPP

#include <vkexec/record.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec::test {

[[nodiscard]] inline auto
  record_image_barrier(VkPipelineStageFlags source, VkPipelineStageFlags destination, VkImageMemoryBarrier barrier)
{
  return record([source, destination, barrier](VkCommandBuffer cmd) -> void {
    vkCmdPipelineBarrier(cmd, source, destination, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  });
}

[[nodiscard]] inline auto record_host_visibility(VkBuffer buffer, VkPipelineStageFlags source, VkAccessFlags writes)
{
  return record([buffer, source, writes](VkCommandBuffer cmd) -> void {
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = writes;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, source, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  });
}

}// namespace vkexec::test

#endif// VKEXEC_TEST_NATIVE_BARRIERS_HPP
