#include "native_barriers.hpp"
// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "native_memory.hpp"
#include "test_helpers.hpp"
#include "vkexec/detail/vk_bootstrap_feature.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/vulkan_requirements.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace {

constexpr VkExtent2D extent{ .width = 32, .height = 32 };
constexpr float clear_r = 0.1F;
constexpr float clear_g = 0.2F;
constexpr float clear_b = 0.3F;
constexpr float clear_a = 1.0F;

auto make_rendering_context() -> std::unique_ptr<vkexec::context>
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 3;
  VkPhysicalDeviceDynamicRenderingFeatures feature{};
  feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
  feature.dynamicRendering = VK_TRUE;
  vkexec::detail::require_extension_feature(requirements, feature);
  return vkexec::test::require_context({ .requirements_ = std::move(requirements) });
}

}// namespace

TEST_CASE("dynamic rendering begins and ends on a color target", "[vkexec][rendering][gpu]")
{
  auto ctx = make_rendering_context();
  // Core commands. Vulkan 1.2 + VK_KHR_dynamic_rendering uses the KHR entry points.
  REQUIRE(ctx->api_version() >= VK_API_VERSION_1_3);
  REQUIRE(ctx->graphics_queue() != VK_NULL_HANDLE);
  constexpr VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
  auto img = vkexec::test::require_value(vkexec::examples::allocated_image::make(
    *ctx, vkexec::examples::image_2d_info(extent, format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)));
  auto view = vkexec::test::require_value(
    vkexec::examples::image_view::make(ctx->device(), img.handle(), format, vkexec::examples::whole_mip()));

  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::on_queue(ctx->graphics_queue_ref())
              | vkexec::record([image = img.handle()](VkCommandBuffer cmd) -> void {
                  VkImageMemoryBarrier barrier{};
                  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                  barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                  barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                  barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                  barrier.image = image;
                  barrier.subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1 };
                  vkCmdPipelineBarrier(cmd,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    0,
                    0,
                    nullptr,
                    0,
                    nullptr,
                    1,
                    &barrier);
                })
              | vkexec::record([target = view.handle()](VkCommandBuffer cmd) -> void {
                  VkRenderingAttachmentInfo color{};
                  color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                  color.imageView = target;
                  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                  color.clearValue.color = { { clear_r, clear_g, clear_b, clear_a } };

                  VkRenderingInfo rendering{};
                  rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                  rendering.renderArea.extent = extent;
                  rendering.layerCount = 1;
                  rendering.colorAttachmentCount = 1;
                  rendering.pColorAttachments = &color;
                  vkCmdBeginRendering(cmd, &rendering);
                  vkCmdEndRendering(cmd);
                });
  auto const completed = stdexec::sync_wait(std::move(work));
  REQUIRE(completed.has_value());
}

TEST_CASE("dynamic rendering to one mip preserves another mip in the graph", "[vkexec][rendering][gpu][ranges]")
{
  constexpr std::uint32_t base_extent = 4;
  constexpr std::uint32_t target_extent = 2;
  constexpr std::uint32_t target_mip = 1;
  constexpr std::uint32_t mip_count = 2;
  constexpr std::uint32_t one = 1;
  constexpr VkDeviceSize pixel_bytes = 4;
  constexpr VkDeviceSize base_bytes =
    static_cast<VkDeviceSize>(base_extent) * static_cast<VkDeviceSize>(base_extent) * pixel_bytes;
  constexpr VkDeviceSize target_bytes =
    static_cast<VkDeviceSize>(target_extent) * static_cast<VkDeviceSize>(target_extent) * pixel_bytes;
  constexpr std::size_t channels = 4;
  constexpr std::byte full_channel{ 255 };
  constexpr std::array<std::byte, channels> base_color{ std::byte{}, full_channel, std::byte{}, full_channel };
  constexpr std::array<std::byte, channels> target_color{ full_channel, std::byte{}, std::byte{}, full_channel };
  auto ctx = make_rendering_context();
  REQUIRE(ctx->api_version() >= VK_API_VERSION_1_3);
  REQUIRE(ctx->graphics_queue() != VK_NULL_HANDLE);
  auto image_info = vkexec::examples::image_2d_info({ .width = base_extent, .height = base_extent },
    VK_FORMAT_R8G8B8A8_UNORM,
    static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
      | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT));
  image_info.mipLevels = mip_count;
  auto image = vkexec::test::require_value(vkexec::examples::allocated_image::make(*ctx, image_info));
  VkImageSubresourceRange const base{ .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = one,
    .baseArrayLayer = 0,
    .layerCount = one };
  auto target = base;
  target.baseMipLevel = target_mip;
  auto view = vkexec::test::require_value(
    vkexec::examples::image_view::make(ctx->device(), image.handle(), VK_FORMAT_R8G8B8A8_UNORM, target));
  auto readback = vkexec::test::require_value(vkexec::examples::allocated_buffer::make(
    *ctx, base_bytes + target_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
  auto *const handle = image.handle();
  auto *const output = readback.handle();
  auto *const target_view = view.handle();
  auto graph =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::on_queue(ctx->graphics_queue_ref())
    | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresourceRange = base })
    | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresourceRange = target })
    | vkexec::record([handle, base](VkCommandBuffer cmd) -> void {
        VkClearColorValue const color{ .float32 = { 0.0F, 1.0F, 0.0F, 1.0F } };
        vkCmdClearColorImage(cmd, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, one, &base);
      })
    | vkexec::record([target_view](VkCommandBuffer cmd) -> void {
        VkRenderingAttachmentInfo color{};
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = target_view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = { { 1.0F, 0.0F, 0.0F, 1.0F } };
        VkRenderingInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering.renderArea.extent = { .width = target_extent, .height = target_extent };
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdEndRendering(cmd);
      })
    | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresourceRange = base })
    | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresourceRange = target })
    | vkexec::record([handle, output](VkCommandBuffer cmd) -> void {
        std::array<VkBufferImageCopy, mip_count> const copies{
          VkBufferImageCopy{ .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .mipLevel = 0,
              .baseArrayLayer = 0,
              .layerCount = one },
            .imageOffset = {},
            .imageExtent = { .width = base_extent, .height = base_extent, .depth = one } },
          VkBufferImageCopy{ .bufferOffset = base_bytes,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .mipLevel = target_mip,
              .baseArrayLayer = 0,
              .layerCount = one },
            .imageOffset = {},
            .imageExtent = { .width = target_extent, .height = target_extent, .depth = one } }
        };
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
    auto const &expected = index < base_bytes ? base_color : target_color;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
    REQUIRE(bytes[index] == expected.at(index % channels));
  }
}

// NOLINTEND(readability-function-cognitive-complexity)
