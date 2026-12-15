#include "native_barriers.hpp"
#include <vkexec/result.hpp>
// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/resource_allocator.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace {

constexpr VkDeviceSize buffer_size = 512;
constexpr VkDeviceSize half_size = 256;
constexpr VkDeviceSize snapshot_begin = 128;
constexpr VkDeviceSize overwrite_begin = 192;
constexpr VkDeviceSize overwrite_size = 128;
constexpr std::uint32_t first_pattern = 0x12345678U;
constexpr std::uint32_t second_pattern = 0xABCDEF01U;
constexpr std::uint32_t overwrite_pattern = 0x87654321U;
constexpr std::uint32_t copy_count = 1;
constexpr std::uint32_t mip_count = 4;
constexpr std::uint32_t image_extent = 8;
constexpr std::uint32_t one_layer = 1;
constexpr std::size_t channels = 4;
constexpr std::byte full_channel{ 255 };
constexpr std::array<std::byte, channels> expected_pixel{ full_channel, std::byte{}, full_channel, full_channel };

[[nodiscard]] constexpr auto mip_range(std::uint32_t mip, std::uint32_t count = 1) -> VkImageSubresourceRange
{
  return { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = mip,
    .levelCount = count,
    .baseArrayLayer = 0,
    .layerCount = one_layer };
}

}// namespace

TEST_CASE("buffer suballocations preserve data across partial graph overlaps", "[vkexec][gpu][ranges]")
{
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto source = vkexec::test::sync_wait_value(vkexec::allocate_buffer(allocator,
    vkexec::buffer_create_info{ .size_ = buffer_size,
      .usage_ = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .memory_ = vkexec::memory_domain::device_local }));
  auto readback = vkexec::test::sync_wait_value(vkexec::allocate_buffer(allocator,
    vkexec::buffer_create_info{ .size_ = half_size + buffer_size,
      .usage_ = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .memory_ = vkexec::memory_domain::staging }));
  auto *const buffer = source.handle();
  auto *const output = readback.handle();
  auto dependency = vkexec::record([](VkCommandBuffer cmd) -> void {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  });
  auto graph =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::record([buffer](VkCommandBuffer cmd) -> void {
      vkCmdFillBuffer(cmd, buffer, 0, half_size, first_pattern);
      vkCmdFillBuffer(cmd, buffer, half_size, half_size, second_pattern);
    })
    | dependency | vkexec::record([buffer, output](VkCommandBuffer cmd) -> void {
        VkBufferCopy const copy{ .srcOffset = snapshot_begin, .dstOffset = 0, .size = half_size };
        vkCmdCopyBuffer(cmd, buffer, output, copy_count, &copy);
      })
    | dependency | vkexec::record([buffer](VkCommandBuffer cmd) -> void {
        vkCmdFillBuffer(cmd, buffer, overwrite_begin, overwrite_size, overwrite_pattern);
      })
    | dependency | vkexec::record([buffer, output](VkCommandBuffer cmd) -> void {
        VkBufferCopy const copy{ .srcOffset = 0, .dstOffset = half_size, .size = buffer_size };
        vkCmdCopyBuffer(cmd, buffer, output, copy_count, &copy);
      })
    | vkexec::test::record_host_visibility(output, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  auto const waited = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(waited));
  REQUIRE(readback.invalidate());
  auto const bytes = readback.mapped();
  for (VkDeviceSize offset{}; offset < readback.size(); offset += sizeof(std::uint32_t)) {
    std::uint32_t actual{};
    auto const word = bytes.subspan(offset, sizeof(actual));
    std::memcpy(&actual, word.data(), sizeof(actual));
    bool const snapshot = offset < half_size;
    auto const source_offset = snapshot ? offset + snapshot_begin : offset - half_size;
    auto const expected = [snapshot, source_offset]() -> std::uint32_t {
      if (!snapshot && source_offset >= overwrite_begin && source_offset < overwrite_begin + overwrite_size) {
        return overwrite_pattern;
      }
      if (source_offset < half_size) { return first_pattern; }
      return second_pattern;
    }();
    REQUIRE(actual == expected);
  }
}

TEST_CASE("mipmap graph uses disjoint mips in each blit and verifies every output", "[vkexec][gpu][ranges]")
{
  auto ctx = vkexec::test::require_context();
  constexpr VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
  VkFormatProperties properties{};
  vkGetPhysicalDeviceFormatProperties(ctx->physical_device(), format, &properties);
  constexpr VkFormatFeatureFlags required_features = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
  if ((properties.optimalTilingFeatures & required_features) != required_features) { SKIP("RGBA8 blits unavailable"); }
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto image = vkexec::test::sync_wait_value(vkexec::allocate_image(allocator,
    vkexec::image_create_info{ .extent_ = { .width = image_extent, .height = image_extent, .depth = 1 },
      .format_ = format,
      .usage_ = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .mip_levels_ = mip_count,
      .queue_families_ = {} }));
  std::array<VkBufferImageCopy, mip_count> copies{};
  VkDeviceSize readback_size{};
  for (std::uint32_t mip{}; mip < mip_count; ++mip) {
    auto const extent = image_extent >> mip;
    copies.at(mip) = VkBufferImageCopy{ .bufferOffset = readback_size,
      .bufferRowLength = 0,
      .bufferImageHeight = 0,
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = mip,
        .baseArrayLayer = 0,
        .layerCount = one_layer },
      .imageOffset = {},
      .imageExtent = { .width = extent, .height = extent, .depth = 1 } };
    readback_size += static_cast<VkDeviceSize>(extent) * extent * channels;
  }
  auto readback = vkexec::test::sync_wait_value(vkexec::allocate_buffer(allocator,
    vkexec::buffer_create_info{
      .size_ = readback_size, .usage_ = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .memory_ = vkexec::memory_domain::staging }));
  auto *const handle = image.handle();
  auto *const output = readback.handle();
  auto graph =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::record([handle, output, &copies](VkCommandBuffer cmd) -> void {
      auto transition = [handle, cmd](std::uint32_t mip, VkImageLayout before, VkImageLayout after) -> void {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask =
          before == VK_IMAGE_LAYOUT_UNDEFINED ? 0U : VkAccessFlags{ VK_ACCESS_TRANSFER_WRITE_BIT };
        barrier.dstAccessMask =
          after == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.oldLayout = before;
        barrier.newLayout = after;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = handle;
        barrier.subresourceRange = mip_range(mip);
        vkCmdPipelineBarrier(
          cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
      };
      transition(0, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      VkClearColorValue const color{ .float32 = { 1.0F, 0.0F, 1.0F, 1.0F } };
      auto const first = mip_range(0);
      vkCmdClearColorImage(cmd, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &first);
      for (std::uint32_t mip = 1; mip < mip_count; ++mip) {
        transition(mip - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(mip, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        auto const source = static_cast<std::int32_t>(image_extent >> (mip - 1));
        auto const destination = static_cast<std::int32_t>(image_extent >> mip);
        VkImageBlit region{};
        region.srcSubresource = {
          .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = mip - 1, .baseArrayLayer = 0, .layerCount = 1
        };
        region.dstSubresource = {
          .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = mip, .baseArrayLayer = 0, .layerCount = 1
        };
        region.srcOffsets[1] = { .x = source, .y = source, .z = 1 };
        region.dstOffsets[1] = { .x = destination, .y = destination, .z = 1 };
        vkCmdBlitImage(cmd,
          handle,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          handle,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          1,
          &region,
          VK_FILTER_NEAREST);
      }
      transition(mip_count - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      vkCmdCopyImageToBuffer(cmd,
        handle,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        output,
        static_cast<std::uint32_t>(copies.size()),
        copies.data());
    })
    | vkexec::test::record_host_visibility(output, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  auto const waited = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(waited));
  REQUIRE(readback.invalidate());
  auto const bytes = readback.mapped();
  for (std::size_t index{}; index < bytes.size(); ++index) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
    REQUIRE(bytes[index] == expected_pixel.at(index % channels));
  }
}

// NOLINTEND(readability-function-cognitive-complexity)
