// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/resource_allocator.hpp>
#include <vkexec/resource_use.hpp>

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

[[nodiscard]] auto host_read_barrier(VkBuffer buffer) -> decltype(auto)
{
  return vkexec::barrier::buffer({ .buffer_ = buffer,
    .src_stage_ = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    .dst_stage_ = VK_PIPELINE_STAGE_2_HOST_BIT,
    .src_access_ = VK_ACCESS_2_TRANSFER_WRITE_BIT,
    .dst_access_ = VK_ACCESS_2_HOST_READ_BIT });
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
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::custom_pass(vkexec::uses(vkexec::buffer_extent{ .buffer_ = buffer, .size_ = buffer_size },
                            vkexec::buffer_extent{ .buffer_ = output, .size_ = half_size + buffer_size },
                            vkexec::write(buffer, 0, half_size, vkexec::buffer_usage::transfer_destination),
                            vkexec::write(buffer, half_size, half_size, vkexec::buffer_usage::transfer_destination)),
      [buffer](VkCommandBuffer cmd) -> void {
        vkCmdFillBuffer(cmd, buffer, 0, half_size, first_pattern);
        vkCmdFillBuffer(cmd, buffer, half_size, half_size, second_pattern);
      })
    | vkexec::custom_pass(
      vkexec::uses(vkexec::read(buffer, snapshot_begin, half_size, vkexec::buffer_usage::transfer_source),
        vkexec::write(output, 0, half_size, vkexec::buffer_usage::transfer_destination)),
      [buffer, output](VkCommandBuffer cmd) -> void {
        VkBufferCopy const copy{ .srcOffset = snapshot_begin, .dstOffset = 0, .size = half_size };
        vkCmdCopyBuffer(cmd, buffer, output, copy_count, &copy);
      })
    | vkexec::custom_pass(
      vkexec::uses(vkexec::write(buffer, overwrite_begin, overwrite_size, vkexec::buffer_usage::transfer_destination)),
      [buffer](VkCommandBuffer cmd) -> void {
        vkCmdFillBuffer(cmd, buffer, overwrite_begin, overwrite_size, overwrite_pattern);
      })
    | vkexec::custom_pass(vkexec::uses(vkexec::read(buffer, vkexec::buffer_usage::transfer_source),
                            vkexec::write(output, half_size, buffer_size, vkexec::buffer_usage::transfer_destination)),
      [buffer, output](VkCommandBuffer cmd) -> void {
        VkBufferCopy const copy{ .srcOffset = 0, .dstOffset = half_size, .size = buffer_size };
        vkCmdCopyBuffer(cmd, buffer, output, copy_count, &copy);
      })
    | host_read_barrier(output);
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
  auto const blit = [handle](std::uint32_t source_mip) -> decltype(auto) {
    auto const destination_mip = source_mip + 1;
    return vkexec::custom_pass(
      vkexec::uses(vkexec::read(handle, mip_range(source_mip), vkexec::image_usage::transfer_source),
        vkexec::write(handle, mip_range(destination_mip), vkexec::image_usage::transfer_destination)),
      [handle, source_mip, destination_mip](VkCommandBuffer cmd) -> void {
        auto const source_extent = static_cast<std::int32_t>(image_extent >> source_mip);
        auto const destination_extent = static_cast<std::int32_t>(image_extent >> destination_mip);
        VkImageBlit const region{ .srcSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                    .mipLevel = source_mip,
                                    .baseArrayLayer = 0,
                                    .layerCount = one_layer },
          .srcOffsets = { {}, { .x = source_extent, .y = source_extent, .z = 1 } },
          .dstSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = destination_mip,
            .baseArrayLayer = 0,
            .layerCount = one_layer },
          .dstOffsets = { {}, { .x = destination_extent, .y = destination_extent, .z = 1 } } };
        vkCmdBlitImage(cmd,
          handle,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          handle,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          copy_count,
          &region,
          VK_FILTER_NEAREST);
      });
  };
  constexpr std::uint32_t first_mip = 0;
  constexpr std::uint32_t second_mip = 1;
  constexpr std::uint32_t third_mip = 2;
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::custom_pass(
      vkexec::uses(vkexec::image_extent{ .image_ = handle, .mip_levels_ = mip_count, .array_layers_ = one_layer },
        vkexec::write(handle, mip_range(first_mip), vkexec::image_usage::transfer_destination)),
      [handle](VkCommandBuffer cmd) -> void {
        VkClearColorValue const color{ .float32 = { 1.0F, 0.0F, 1.0F, 1.0F } };
        auto const first = mip_range(first_mip);
        vkCmdClearColorImage(cmd, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, copy_count, &first);
      })
    | blit(first_mip) | blit(second_mip) | blit(third_mip)
    | vkexec::custom_pass(
      vkexec::uses(vkexec::read(handle, mip_range(first_mip, mip_count), vkexec::image_usage::transfer_source),
        vkexec::write(output, vkexec::buffer_usage::transfer_destination)),
      [handle, output, copies](VkCommandBuffer cmd) -> void {
        vkCmdCopyImageToBuffer(cmd,
          handle,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          output,
          static_cast<std::uint32_t>(copies.size()),
          copies.data());
      })
    | host_read_barrier(output);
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
