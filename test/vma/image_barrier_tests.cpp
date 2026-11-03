// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier.hpp>
#include <vkexec/context.hpp>
#include <vkexec/resource_allocator.hpp>
#include <vkexec/result.hpp>
#include <vkexec_vma/image.hpp>

#include <stdexec/execution.hpp>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>

namespace {

constexpr std::uint32_t width = 32;
constexpr std::uint32_t height = 32;
constexpr std::uint32_t pass_extent = 16;
constexpr std::uint32_t array_layers = 6;
constexpr VkDeviceSize buffer_size = 256;
constexpr VkDeviceSize barrier_offset = 64;
constexpr VkDeviceSize barrier_size = 128;

}// namespace

TEST_CASE("image_barrier transitions a color image to general", "[vkexec][image][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto img = vkexec::test::sync_wait_value(vkexec::vma::factory::make_image(allocator,
    vkexec::vma::image_create_info{
      .width_ = width,
      .height_ = height,
      .usage_ = vkexec::vma::image_usage::color_storage,
    }));

  auto cmd_result = ctx->allocate_command_buffer();
  REQUIRE(cmd_result.has_value());
  auto *cmd = vkexec::expected_take(cmd_result);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);

  REQUIRE(vkexec::image_barrier(*ctx,
    cmd,
    {
      .image_ = img.handle(),
      .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
      .new_layout_ = VK_IMAGE_LAYOUT_GENERAL,
      .src_stage_ = VK_PIPELINE_STAGE_2_NONE,
      .dst_stage_ = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .src_access_ = 0,
      .dst_access_ = VK_ACCESS_2_SHADER_WRITE_BIT,
    }));

  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);
  REQUIRE(ctx->submit_and_wait(cmd));
  ctx->free_command_buffer(cmd);
}

TEST_CASE("resource barriers record finite buffer and image ranges", "[vkexec][barrier][gpu]")
{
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
  auto cmd_result = ctx->allocate_command_buffer();
  REQUIRE(cmd_result.has_value());
  auto *cmd = vkexec::expected_take(cmd_result);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
  auto const family = ctx->queue_family();
  REQUIRE(vkexec::buffer_barrier(*ctx,
    cmd,
    { .buffer_ = buffer.handle(),
      .offset_ = barrier_offset,
      .size_ = barrier_size,
      .src_queue_family_ = family,
      .dst_queue_family_ = family }));
  REQUIRE(vkexec::image_barrier(*ctx,
    cmd,
    { .image_ = img.handle(),
      .range_ = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 2,
        .levelCount = 2,
        .baseArrayLayer = 3,
        .layerCount = 2 },
      .new_layout_ = VK_IMAGE_LAYOUT_GENERAL,
      .src_queue_family_ = family,
      .dst_queue_family_ = family }));
  REQUIRE(vkexec::image_barrier(*ctx,
    cmd,
    { .image_ = img.handle(),
      .range_ = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = VK_REMAINING_MIP_LEVELS,
        .baseArrayLayer = 0,
        .layerCount = VK_REMAINING_ARRAY_LAYERS },
      .new_layout_ = VK_IMAGE_LAYOUT_GENERAL }));
  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);
  REQUIRE(ctx->submit_and_wait(cmd));
  ctx->free_command_buffer(cmd);
}

TEST_CASE("resource barrier pass steps execute", "[vkexec][barrier][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto buffer = vkexec::test::sync_wait_value(vkexec::allocate_buffer(
    allocator, vkexec::buffer_create_info{ .size_ = buffer_size, .usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT }));
  auto img = vkexec::test::sync_wait_value(vkexec::allocate_image(allocator,
    vkexec::image_create_info{ .extent_ = { .width = pass_extent, .height = pass_extent, .depth = 1 },
      .format_ = VK_FORMAT_R8G8B8A8_UNORM,
      .usage_ = VK_IMAGE_USAGE_STORAGE_BIT,
      .queue_families_ = {} }));
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::barrier::buffer({ .buffer_ = buffer.handle(), .offset_ = barrier_offset, .size_ = barrier_size })
    | vkexec::barrier::image({ .image_ = img.handle(), .new_layout_ = VK_IMAGE_LAYOUT_GENERAL });
  auto waited = vkexec::test::sync_wait_sender(graph);
  REQUIRE(vkexec::test::sync_wait_completed(waited));
}

// NOLINTEND(readability-function-cognitive-complexity)
