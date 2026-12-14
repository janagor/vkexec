// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier.hpp>
#include <vkexec/context.hpp>
#include <vkexec/image_view.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/resource_allocator.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/dynamic_rendering.hpp>
#include <vkexec_features/feature.hpp>
#include <vkexec_vma/image.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace {

constexpr std::uint32_t width = 32;
constexpr std::uint32_t height = 32;
constexpr float clear_r = 0.1F;
constexpr float clear_g = 0.2F;
constexpr float clear_b = 0.3F;
constexpr float clear_a = 1.0F;

}// namespace

TEST_CASE("dynamic rendering begins and ends on a color target", "[vkexec][rendering][gpu]")
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 3;
  vkexec::feat::configure<vkexec::feat::dynamic_rendering>(requirements);

  auto ctx = vkexec::test::require_context({ .requirements_ = std::move(requirements) });
  // Core commands. Vulkan 1.2 + VK_KHR_dynamic_rendering uses the KHR entry points.
  REQUIRE(ctx->api_version() >= VK_API_VERSION_1_3);
  REQUIRE(ctx->graphics_queue() != VK_NULL_HANDLE);
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto img = vkexec::test::sync_wait_value(vkexec::vma::factory::make_image(allocator,
    vkexec::vma::image_create_info{
      .width_ = width,
      .height_ = height,
      .usage_ = vkexec::vma::image_usage::color_storage,
    }));
  auto view = vkexec::test::sync_wait_value(vkexec::vma::factory::make_image_view(*ctx, img));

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
              | vkexec::record([target = view.handle(), extent = img.extent()](VkCommandBuffer cmd) -> void {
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
  constexpr std::uint32_t api_major = 1;
  constexpr std::uint32_t api_minor = 3;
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
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = api_major;
  requirements.api_version_minor_ = api_minor;
  vkexec::feat::configure<vkexec::feat::dynamic_rendering>(requirements);
  auto ctx = vkexec::test::require_context({ .requirements_ = std::move(requirements) });
  REQUIRE(ctx->api_version() >= VK_API_VERSION_1_3);
  REQUIRE(ctx->graphics_queue() != VK_NULL_HANDLE);
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto image = vkexec::test::sync_wait_value(vkexec::allocate_image(allocator,
    vkexec::image_create_info{ .extent_ = { .width = base_extent, .height = base_extent, .depth = one },
      .format_ = VK_FORMAT_R8G8B8A8_UNORM,
      .usage_ = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT),
      .mip_levels_ = mip_count,
      .queue_families_ = {} }));
  VkImageSubresourceRange const base{ .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = one,
    .baseArrayLayer = 0,
    .layerCount = one };
  auto target = base;
  target.baseMipLevel = target_mip;
  auto view = vkexec::test::sync_wait_value(vkexec::factory::make_image_view(
    *ctx, image.handle(), vkexec::image_view_create_info{ .format_ = VK_FORMAT_R8G8B8A8_UNORM, .range_ = target }));
  auto readback = vkexec::test::sync_wait_value(vkexec::allocate_buffer(allocator,
    vkexec::buffer_create_info{ .size_ = base_bytes + target_bytes,
      .usage_ = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .memory_ = vkexec::memory_domain::staging }));
  auto *const handle = image.handle();
  auto *const output = readback.handle();
  auto *const target_view = view.handle();
  auto graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::on_queue(ctx->graphics_queue_ref())
               | vkexec::barrier::image({ .image_ = handle,
                 .range_ = base,
                 .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
                 .new_layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 .dst_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .dst_access_ = VK_ACCESS_TRANSFER_WRITE_BIT })
               | vkexec::barrier::image({ .image_ = handle,
                 .range_ = target,
                 .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
                 .new_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 .dst_stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 .dst_access_ = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT })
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
               | vkexec::barrier::image({ .image_ = handle,
                 .range_ = base,
                 .old_layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 .new_layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 .src_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .dst_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .src_access_ = VK_ACCESS_TRANSFER_WRITE_BIT,
                 .dst_access_ = VK_ACCESS_TRANSFER_READ_BIT })
               | vkexec::barrier::image({ .image_ = handle,
                 .range_ = target,
                 .old_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 .new_layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 .src_stage_ = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 .dst_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .src_access_ = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 .dst_access_ = VK_ACCESS_TRANSFER_READ_BIT })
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
               | vkexec::barrier::buffer({ .buffer_ = output,
                 .src_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .dst_stage_ = VK_PIPELINE_STAGE_HOST_BIT,
                 .src_access_ = VK_ACCESS_TRANSFER_WRITE_BIT,
                 .dst_access_ = VK_ACCESS_HOST_READ_BIT });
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
