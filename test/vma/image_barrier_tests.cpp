#include "native_barriers.hpp"
#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/resource_allocator.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <cstdint>

TEST_CASE("native resource barriers record finite buffer and image ranges", "[vkexec][barrier][gpu]")
{
  constexpr std::uint32_t width = 32;
  constexpr std::uint32_t height = 32;
  constexpr std::uint32_t array_layers = 6;
  constexpr VkDeviceSize buffer_size = 256;
  constexpr VkDeviceSize barrier_offset = 64;
  constexpr VkDeviceSize barrier_size = 128;
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto buffer = vkexec::test::sync_wait_value(vkexec::allocate_buffer(
    allocator, vkexec::buffer_create_info{ .size_ = buffer_size, .usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT }));
  auto img = vkexec::test::sync_wait_value(vkexec::allocate_image(allocator,
    vkexec::image_create_info{
      .extent_ = { .width = width, .height = height, .depth = 1 },
      .format_ = VK_FORMAT_R8G8B8A8_UNORM,
      .usage_ = VK_IMAGE_USAGE_STORAGE_BIT,
      .mip_levels_ = 4,
      .array_layers_ = array_layers,
      .queue_families_ = {},
    }));

  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::record([handle = buffer.handle()](VkCommandBuffer cmd) -> void {
                   VkBufferMemoryBarrier barrier{};
                   barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                   barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                   barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                   barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                   barrier.buffer = handle;
                   barrier.offset = barrier_offset;
                   barrier.size = barrier_size;
                   vkCmdPipelineBarrier(cmd,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     0,
                     0,
                     nullptr,
                     1,
                     &barrier,
                     0,
                     nullptr);
                 })
               | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                   .pNext = nullptr,
                   .srcAccessMask = 0,
                   .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                   .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                   .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                   .image = img.handle(),
                   .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                     .baseMipLevel = 2,
                     .levelCount = 2,
                     .baseArrayLayer = 3,
                     .layerCount = 2 } });
  REQUIRE(stdexec::sync_wait(graph));
}
