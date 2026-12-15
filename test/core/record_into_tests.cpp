#include "native_barriers.hpp"
#include "recording_buffer.hpp"
#include "recording_compute.hpp"
#include "recording_steps.hpp"
#include "test_helpers.hpp"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexec/execution.hpp>
#include <utility>
#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/detail/recording_sender.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/recorded_sequence.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>
#include <vulkan/vulkan_core.h>

namespace {
constexpr std::uint32_t image_extent = 16;
constexpr std::size_t readback_word_count = vkexec::test::recording_buffer::byte_size / sizeof(std::uint32_t);

struct observed_step
{
  int *recorded_;
  int *completed_;
  int *committed_;
  std::uint64_t *identity_;
  bool fail_recording_{};
  auto record(vkexec::queue_context &ctx,
    VkCommandBuffer command_buffer,
    vkexec::detail::pass_recording_info const &info) const -> vkexec::status
  {
    (void)ctx;
    (void)command_buffer;
    ++*recorded_;
    auto const submission_id = info.ensure_submission_id();
    if (*identity_ == 0) { *identity_ = submission_id; }
    CHECK(*identity_ == submission_id);
    if (fail_recording_) { return vkexec::fail(vkexec::errc::invalid_argument, "test recording failure"); }
    return {};
  }
  auto after_gpu() const -> void { ++*completed_; }
  auto commit_after_gpu() const -> void { ++*committed_; }
};
}// namespace


TEST_CASE("external recording validates inputs and supports empty graphs", "[vkexec][record_into]")
{
  auto ctx = vkexec::test::require_context();
  auto graph = vkexec::detail::pass_sequence_sender<>{};
  graph.state_ = &*ctx;
  CHECK(!(vkexec::record_into(*ctx, VK_NULL_HANDLE, graph, { vkexec::detail::context_access::queue_info(*ctx) })));
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  auto foreign = graph;
  foreign.state_ = nullptr;
  CHECK(!(vkexec::record_into(*ctx, scope.cmd_, foreign, { vkexec::detail::context_access::queue_info(*ctx) })));
  auto wrong_queue = vkexec::detail::context_access::queue_info(*ctx);
  ++wrong_queue.family_;
  CHECK(!(vkexec::record_into(*ctx, scope.cmd_, graph, { wrong_queue })));
  auto empty = vkexec::record_into(*ctx, scope.cmd_, graph, { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE(empty);
  REQUIRE(scope.end_recording());
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  REQUIRE(empty->abandon());
}


TEST_CASE("native recording supports direct and indirect dispatch plus copy", "[vkexec][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto allocated = vkexec::test::recording_buffer::make(ctx.physical_device(), ctx->device());
  REQUIRE(allocated);
  auto buffer = std::move(*allocated);
  auto readback_allocation =
    vkexec::test::recording_buffer::make(ctx.physical_device(), ctx->device(), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  REQUIRE(readback_allocation);
  auto readback = std::move(*readback_allocation);
  auto pipeline = vkexec::test::make_recording_compute(ctx->device(), buffer->buffer_, buffer->byte_size);
  REQUIRE(pipeline);
  auto compute = std::move(*pipeline);
  auto dependency = vkexec::record([](VkCommandBuffer cmd) -> void {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0,
      1,
      &barrier,
      0,
      nullptr,
      0,
      nullptr);
  });
  auto graph =
    stdexec::schedule(ctx->get_scheduler()) | vkexec::record([handle = buffer->buffer_](VkCommandBuffer cmd) -> void {
      vkCmdFillBuffer(cmd, handle, 0, vkexec::test::recording_buffer::byte_size, 1);
    })
    | dependency | vkexec::record([&compute](VkCommandBuffer cmd) -> void {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute->pipeline_);
        vkCmdBindDescriptorSets(
          cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute->layout_, 0, 1, &compute->set_, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
      })
    | dependency | vkexec::record([](VkCommandBuffer cmd) -> void { vkCmdDispatch(cmd, 1, 1, 1); }) | dependency
    | vkexec::record([handle = buffer->buffer_](VkCommandBuffer cmd) -> void { vkCmdDispatchIndirect(cmd, handle, 0); })
    | dependency
    | vkexec::record([source = buffer->buffer_, destination = readback->buffer_](VkCommandBuffer cmd) -> void {
        VkBufferCopy const region{ .srcOffset = 0, .dstOffset = 0, .size = vkexec::test::recording_buffer::byte_size };
        vkCmdCopyBuffer(cmd, source, destination, 1, &region);
      })
    | vkexec::test::record_host_visibility(
      readback->buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  SECTION("vkexec-managed submission") { REQUIRE(stdexec::sync_wait(graph)); }
  SECTION("caller-owned command buffer")
  {
    auto opened = vkexec::detail::submit_scope::open(*ctx);
    REQUIRE(opened);
    auto scope = vkexec::expected_take(opened);
    auto recorded = vkexec::record_into(*ctx, scope.cmd_, graph, { vkexec::detail::context_access::queue_info(*ctx) });
    REQUIRE(recorded);
    vkexec::recorded_sequence destination;
    destination = vkexec::expected_take(recorded);
    REQUIRE(scope.end_recording());
    REQUIRE(vkexec::detail::context_access::submit_and_wait(*ctx, scope.cmd_));
    REQUIRE(destination.mark_submitted());
    REQUIRE(destination.complete());
  }
  void *mapped{};
  REQUIRE(vkMapMemory(ctx->device(), readback->memory_, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = readback->memory_;
  range.size = VK_WHOLE_SIZE;
  auto const invalidated = vkInvalidateMappedMemoryRanges(ctx->device(), 1, &range);
  std::array<std::uint32_t, readback_word_count> values{};
  if (invalidated == VK_SUCCESS) { std::memcpy(values.data(), mapped, sizeof(values)); }
  vkUnmapMemory(ctx->device(), readback->memory_);
  CHECK(invalidated == VK_SUCCESS);
  for (std::size_t index{}; index < values.size(); ++index) { CHECK(values.at(index) == (index == 3 ? 4U : 1U)); }
}

namespace {
struct recording_image
{
  VkDevice device_{};
  VkImage image_{};
  VkDeviceMemory memory_{};
  explicit recording_image(VkDevice value) : device_(value) {}
  recording_image(recording_image const &) = delete;
  auto operator=(recording_image const &) -> recording_image & = delete;
  recording_image(recording_image &&) = delete;
  auto operator=(recording_image &&) -> recording_image & = delete;
  ~recording_image()
  {
    if (image_ != VK_NULL_HANDLE) { vkDestroyImage(device_, image_, nullptr); }
    if (memory_ != VK_NULL_HANDLE) { vkFreeMemory(device_, memory_, nullptr); }
  }
};
}// namespace

TEST_CASE("external image transitions cover mip and layer subresources", "[vkexec][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  recording_image image{ ctx->device() };
  VkImageCreateInfo info{ .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    .pNext = nullptr,
    .flags = {},
    .imageType = VK_IMAGE_TYPE_2D,
    .format = VK_FORMAT_UNDEFINED,
    .extent = {},
    .mipLevels = {},
    .arrayLayers = {},
    .samples = VK_SAMPLE_COUNT_1_BIT,
    .tiling = VK_IMAGE_TILING_OPTIMAL,
    .usage = {},
    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    .queueFamilyIndexCount = {},
    .pQueueFamilyIndices = nullptr,
    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = VK_FORMAT_R8G8B8A8_UNORM;
  info.extent = { .width = image_extent, .height = image_extent, .depth = 1 };
  info.mipLevels = 2;
  info.arrayLayers = 2;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = VkImageUsageFlags{ VK_IMAGE_USAGE_TRANSFER_DST_BIT } | VkImageUsageFlags{ VK_IMAGE_USAGE_SAMPLED_BIT }
               | VkImageUsageFlags{ VK_IMAGE_USAGE_STORAGE_BIT };
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  REQUIRE(vkCreateImage(ctx->device(), &info, nullptr, &image.image_) == VK_SUCCESS);
  VkMemoryRequirements requirements{};
  vkGetImageMemoryRequirements(ctx->device(), image.image_, &requirements);
  VkPhysicalDeviceMemoryProperties properties{};
  vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &properties);
  VkMemoryAllocateInfo allocation{};
  allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocation.allocationSize = requirements.size;
  for (std::uint32_t index{}; index < properties.memoryTypeCount; ++index) {
    if ((requirements.memoryTypeBits & (1U << index)) != 0) {
      allocation.memoryTypeIndex = index;
      break;
    }
  }
  REQUIRE(vkAllocateMemory(ctx->device(), &allocation, nullptr, &image.memory_) == VK_SUCCESS);
  REQUIRE(vkBindImageMemory(ctx->device(), image.image_, image.memory_, 0) == VK_SUCCESS);
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  VkImageSubresourceRange const all{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = 2, .baseArrayLayer = 0, .layerCount = 2
  };
  VkImageSubresourceRange const part{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 1, .levelCount = 1, .baseArrayLayer = 1, .layerCount = 1
  };
  auto graph = stdexec::schedule(ctx->get_scheduler())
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
                   .image = image.image_,
                   .subresourceRange = all })
               | vkexec::record([handle = image.image_, all](VkCommandBuffer cmd) -> void {
                   VkClearColorValue const color{};
                   vkCmdClearColorImage(cmd, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &all);
                 })
               | vkexec::test::record_image_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VkImageMemoryBarrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                   .pNext = nullptr,
                   .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                   .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                   .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                   .image = image.image_,
                   .subresourceRange = part });
  auto recorded =
    vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE(recorded);
  REQUIRE(scope.end_recording());
  REQUIRE(vkexec::detail::context_access::submit_and_wait(*ctx, scope.cmd_));
  REQUIRE(recorded->mark_submitted());
  REQUIRE(recorded->complete());
}

TEST_CASE("abandonment releases steps without completion callbacks", "[vkexec][record_into]")
{
  auto ctx = vkexec::test::require_context();
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  int recorded{};
  int completed{};
  int committed{};
  std::uint64_t identity{};
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::test::recording_step(observed_step{
                 .recorded_ = &recorded, .completed_ = &completed, .committed_ = &committed, .identity_ = &identity });
  auto outcome =
    vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE(outcome);
  CHECK(recorded == 1);
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  REQUIRE(outcome->abandon());
  CHECK(completed == 0);
  CHECK(committed == 0);
  CHECK(!(outcome->complete()));
}

TEST_CASE("external recording failure prevents later callbacks and completion", "[vkexec][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  int calls{};
  int completed{};
  int committed{};
  std::uint64_t identity{};
  bool skipped = true;
  auto work = stdexec::schedule(ctx->get_scheduler())
              | vkexec::test::recording_step(observed_step{ .recorded_ = &calls,
                .completed_ = &completed,
                .committed_ = &committed,
                .identity_ = &identity,
                .fail_recording_ = true })
              | vkexec::record([&skipped](VkCommandBuffer /*cmd*/) -> void { skipped = false; });
  auto failed =
    vkexec::record_into(*ctx, scope.cmd_, std::move(work), { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE_FALSE(failed);
  CHECK(failed.error().detail_ == "test recording failure");
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  CHECK(calls == 1);
  CHECK(skipped);
  CHECK(completed == 0);
  CHECK(committed == 0);
}

TEST_CASE("external sequence retains callbacks until caller confirms retirement", "[vkexec][gpu][record_into]")
{
  auto ctx = vkexec::test::require_context();
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  int recorded{};
  int completed{};
  int committed{};
  std::uint64_t identity{};
  auto step = [&]() -> auto {
    return vkexec::test::recording_step(observed_step{
      .recorded_ = &recorded, .completed_ = &completed, .committed_ = &committed, .identity_ = &identity });
  };
  auto work = stdexec::schedule(ctx->get_scheduler()) | step() | step();
  auto retained =
    vkexec::record_into(*ctx, scope.cmd_, std::move(work), { vkexec::detail::context_access::queue_info(*ctx) });
  REQUIRE(retained);
  CHECK(recorded == 2);
  CHECK(completed == 0);
  CHECK(committed == 0);
  REQUIRE(scope.end_recording());
  REQUIRE(vkexec::detail::context_access::submit_and_wait(*ctx, scope.cmd_));
  CHECK(completed == 0);
  REQUIRE(retained->mark_submitted());
  REQUIRE(retained->complete());
  CHECK(completed == 2);
  CHECK(committed == 2);
  CHECK_FALSE(retained->complete());
}
