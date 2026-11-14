#include "recording_buffer.hpp"
#include "recording_compute.hpp"
#include "test_helpers.hpp"
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexec/execution.hpp>
#include <utility>
#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/bind_resources.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/pass_execution.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/record_into.hpp>
#include <vkexec/recorded_sequence.hpp>
#include <vkexec/resource_table.hpp>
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
  auto record(vkexec::context &ctx,
    VkCommandBuffer command_buffer,
    vkexec::detail::pass_cleanup &cleanup,
    vkexec::pass_recording_info const &info) const -> vkexec::status
  {
    (void)ctx;
    (void)command_buffer;
    (void)cleanup;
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
  auto graph = vkexec::pass_sequence_sender<>{};
  graph.state_ = vkexec::detail::context_access::state(*ctx);
  CHECK(!(vkexec::record_into(*ctx, VK_NULL_HANDLE, graph, { ctx->compute_queue_ref() })));
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  auto foreign = graph;
  foreign.state_.reset();
  CHECK(!(vkexec::record_into(*ctx, scope.cmd_, foreign, { scope.queue_ })));
  auto wrong_queue = scope.queue_;
  ++wrong_queue.family_;
  CHECK(!(vkexec::record_into(*ctx, scope.cmd_, graph, { wrong_queue })));
  graph.presentation_.emplace();
  CHECK(!(vkexec::record_into(*ctx, scope.cmd_, graph, { scope.queue_ })));
  graph.presentation_.reset();
  auto empty = vkexec::record_into(*ctx, scope.cmd_, graph, { scope.queue_ });
  REQUIRE(empty);
  REQUIRE(scope.end_recording());
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  REQUIRE(empty->abandon());
}


TEST_CASE("external compute and indirect passes retain temporary descriptor bindings", "[vkexec][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto allocated = vkexec::test::recording_buffer::make(*ctx);
  REQUIRE(allocated);
  auto buffer = std::move(*allocated);
  auto readback_allocation = vkexec::test::recording_buffer::make(*ctx, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  REQUIRE(readback_allocation);
  auto readback = std::move(*readback_allocation);
  auto pipeline = vkexec::test::recording_compute::make(*ctx, buffer->buffer_, buffer->byte_size);
  REQUIRE(pipeline);
  auto compute = std::move(*pipeline);
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  auto const table = vkexec::bindings(
    vkexec::resource_binding{ .slot_ = 0, .resource_ = vkexec::buffer_resource(buffer->buffer_, buffer->byte_size) });
  // Binding allocates a temporary descriptor set. Subsequent set-less dispatches
  // reuse it; it must remain valid after record_into returns and until retirement.
  auto bind = vkexec::bind_compute(compute->pipeline_);
  auto dependency = vkexec::custom_pass([&](VkCommandBuffer cmd) -> vkexec::status {
    return vkexec::memory_barrier(*ctx,
      cmd,
      { .src_stage_ = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        .dst_stage_ = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        .src_access_ = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
        .dst_access_ = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT });
  });
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::custom_pass([handle = buffer->buffer_](VkCommandBuffer cmd) -> void {
        vkCmdFillBuffer(cmd, handle, 0, vkexec::test::recording_buffer::byte_size, 1);
      })
    | dependency | vkexec::bind_resources(compute->pipeline_, table) | vkexec::compute_pass(bind, vkexec::dispatch{})
    | dependency | vkexec::compute_pass(bind, vkexec::dispatch{}) | dependency
    | vkexec::compute_pass(bind, vkexec::indirect_dispatch{ .buffer_ = buffer->buffer_, .offset_ = 0 }) | dependency
    | vkexec::custom_pass([source = buffer->buffer_, destination = readback->buffer_](VkCommandBuffer cmd) -> void {
        VkBufferCopy const region{ .srcOffset = 0, .dstOffset = 0, .size = vkexec::test::recording_buffer::byte_size };
        vkCmdCopyBuffer(cmd, source, destination, 1, &region);
      });
  auto recorded = vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { scope.queue_ });
  if (!recorded) {
    INFO(recorded.error().message());
    REQUIRE(recorded);
  }
  REQUIRE(recorded);
  vkexec::recorded_sequence destination;
  destination = vkexec::expected_take(recorded);
  // The graph's final transfer write becomes visible to the caller's host read.
  REQUIRE(vkexec::buffer_barrier(*ctx,
    scope.cmd_,
    vkexec::buffer_barrier_params{ .buffer_ = readback->buffer_,
      .size_ = readback->byte_size,
      .src_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
      .dst_stage_ = VK_PIPELINE_STAGE_HOST_BIT,
      .src_access_ = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dst_access_ = VK_ACCESS_HOST_READ_BIT }));
  REQUIRE(scope.end_recording());
  REQUIRE(ctx->submit_and_wait(scope.cmd_, scope.queue_));
  REQUIRE(destination.mark_submitted());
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
  REQUIRE(destination.complete());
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
  vkGetPhysicalDeviceMemoryProperties(ctx->physical_device(), &properties);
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
               | vkexec::barrier::image({ .image_ = image.image_,
                 .range_ = all,
                 .old_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
                 .new_layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 .dst_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .dst_access_ = VK_ACCESS_TRANSFER_WRITE_BIT })
               | vkexec::custom_pass([handle = image.image_, all](VkCommandBuffer cmd) {
                   VkClearColorValue const color{};
                   vkCmdClearColorImage(cmd, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &all);
                 })
               | vkexec::barrier::image({ .image_ = image.image_,
                 .range_ = part,
                 .old_layout_ = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 .new_layout_ = VK_IMAGE_LAYOUT_GENERAL,
                 .src_stage_ = VK_PIPELINE_STAGE_TRANSFER_BIT,
                 .dst_stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 .src_access_ = VK_ACCESS_TRANSFER_WRITE_BIT,
                 .dst_access_ = VK_ACCESS_SHADER_READ_BIT });
  auto recorded = vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { scope.queue_ });
  REQUIRE(recorded);
  REQUIRE(scope.end_recording());
  REQUIRE(ctx->submit_and_wait(scope.cmd_, scope.queue_));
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
               | vkexec::make_pass_adaptor(observed_step{
                 .recorded_ = &recorded, .completed_ = &completed, .committed_ = &committed, .identity_ = &identity });
  auto outcome = vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { scope.queue_ });
  REQUIRE(outcome);
  CHECK(recorded == 1);
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  REQUIRE(outcome->abandon());
  CHECK(completed == 0);
  CHECK(committed == 0);
  CHECK(!(outcome->complete()));
}

namespace {
struct temporary_descriptor_step
{
  vkexec::handles::compute_pipeline const *pipeline_;
  VkDescriptorSet *set_;
  auto record(vkexec::context &ctx, VkCommandBuffer command_buffer, vkexec::detail::pass_cleanup &cleanup) const
    -> vkexec::status
  {
    (void)command_buffer;
    auto allocated = vkexec::allocate_compute_set(ctx, *pipeline_);
    if (!allocated) { return vkexec::fail(allocated); }
    *set_ = *allocated;
    cleanup.track(pipeline_->descriptor_pool_, *set_);
    return {};
  }
};
}// namespace

TEST_CASE("temporary descriptor cleanup survives return and recording failures do not exhaust pools",
  "[vkexec][record_into][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto allocated = vkexec::test::recording_buffer::make(*ctx);
  REQUIRE(allocated);
  auto buffer = std::move(*allocated);
  auto pipeline = vkexec::test::recording_compute::make(*ctx, buffer->buffer_, buffer->byte_size);
  REQUIRE(pipeline);
  auto compute = std::move(*pipeline);
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  VkDescriptorSet set{};
  auto make_descriptor = [&]() -> auto {
    return vkexec::make_pass_adaptor(temporary_descriptor_step{ .pipeline_ = &compute->pipeline_, .set_ = &set });
  };
  auto graph = stdexec::schedule(ctx->get_scheduler()) | make_descriptor();
  auto recorded = vkexec::record_into(*ctx, scope.cmd_, std::move(graph), { scope.queue_ });
  REQUIRE(recorded);
  std::array const bindings{ vkexec::storage_binding{
    .buffer_ = buffer->buffer_, .byte_size_ = buffer->byte_size, .binding_ = 0 } };
  // Updating this set after return is legal only while the cleanup allocation is live.
  vkexec::write_storage_descriptors(ctx->device(), set, bindings);
  REQUIRE(scope.end_recording());
  REQUIRE(ctx->submit_and_wait(scope.cmd_, scope.queue_));
  vkexec::write_storage_descriptors(ctx->device(), set, bindings);
  REQUIRE(recorded->mark_submitted());
  REQUIRE(recorded->complete());
  // The native fixture pool holds 64 sets. More failures than its capacity must
  // still reach the intended failing step rather than exhausting allocations.
  int calls{};
  int completed{};
  int committed{};
  constexpr int failure_attempt_count = 80;
  for (int index{}; index < failure_attempt_count; ++index) {
    REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    REQUIRE(vkBeginCommandBuffer(scope.cmd_, &begin) == VK_SUCCESS);
    std::uint64_t identity{};
    auto attempt = stdexec::schedule(ctx->get_scheduler()) | make_descriptor()
                   | vkexec::make_pass_adaptor(observed_step{ .recorded_ = &calls,
                     .completed_ = &completed,
                     .committed_ = &committed,
                     .identity_ = &identity,
                     .fail_recording_ = true });
    auto failed = vkexec::record_into(*ctx, scope.cmd_, std::move(attempt), { scope.queue_ });
    REQUIRE(!(failed));
    CHECK(failed.error().detail_ == "test recording failure");
  }
  REQUIRE(vkResetCommandBuffer(scope.cmd_, 0) == VK_SUCCESS);
  CHECK(calls == failure_attempt_count);
  CHECK(completed == 0);
  CHECK(committed == 0);
}

TEST_CASE("external sequence retains callbacks until caller confirms retirement", "[vkexec][gpu][record_into]")
{
  auto ctx = vkexec::test::require_context();
  auto opened = vkexec::detail::submit_scope::open(*ctx);
  REQUIRE(opened);
  auto scope = vkexec::expected_take(opened);
  int recorded{}, completed{}, committed{};
  std::uint64_t identity{};
  auto step = [&] {
    return vkexec::make_pass_adaptor(observed_step{
      .recorded_ = &recorded, .completed_ = &completed, .committed_ = &committed, .identity_ = &identity });
  };
  auto work = stdexec::schedule(ctx->get_scheduler()) | step() | step();
  auto retained = vkexec::record_into(*ctx, scope.cmd_, std::move(work), { scope.queue_ });
  REQUIRE(retained);
  CHECK(recorded == 2);
  CHECK(completed == 0);
  CHECK(committed == 0);
  REQUIRE(scope.end_recording());
  REQUIRE(ctx->submit_and_wait(scope.cmd_, scope.queue_));
  CHECK(completed == 0);
  REQUIRE(retained->mark_submitted());
  REQUIRE(retained->complete());
  CHECK(completed == 2);
  CHECK(committed == 2);
  CHECK_FALSE(retained->complete());
}
