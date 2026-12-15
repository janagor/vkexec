#if defined(__GNUC__) && !defined(__clang__)
// GCC reports a null dereference in stdexec's inlined run-loop dispatch.
// Keep the suppression on the third-party header that owns the diagnostic.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include "offscreen_target.hpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/image_view.hpp>
#include <vkexec/resource_allocator.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sync_wait.hpp>
#include <vkexec_vma/allocator.hpp>
#include <vkexec_vma/image.hpp>

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace vkexec::examples {

struct offscreen_target::state
{
  state() = default;
  state(state const &) = delete;
  auto operator=(state const &) -> state & = delete;
  state(state &&) = delete;
  auto operator=(state &&) -> state & = delete;
  context *ctx_{ nullptr };
  VkExtent2D extent_{};
  std::vector<vma::image> colors_;
  std::vector<owned::image_view> color_views_;
  std::optional<vma::image> depth_;
  std::optional<owned::image_view> depth_view_;
  VkRenderPass pass_{ VK_NULL_HANDLE };
  VkFramebuffer framebuffer_{ VK_NULL_HANDLE };

  ~state()
  {
    if (framebuffer_ != VK_NULL_HANDLE) { vkDestroyFramebuffer(ctx_->device(), framebuffer_, nullptr); }
    if (pass_ != VK_NULL_HANDLE) { vkDestroyRenderPass(ctx_->device(), pass_, nullptr); }
  }
};

offscreen_target::offscreen_target(std::unique_ptr<state> owned) noexcept : state_(std::move(owned)) {}
offscreen_target::offscreen_target(offscreen_target &&) noexcept = default;
auto offscreen_target::operator=(offscreen_target &&) noexcept -> offscreen_target & = default;
offscreen_target::~offscreen_target() = default;

auto offscreen_target::create(context &ctx, vma::allocator &alloc, offscreen_target_config const &config)
  -> result<offscreen_target>
{
  if (config.extent_.width == 0 || config.extent_.height == 0
      || (config.color_formats_.empty() && config.depth_format_ == VK_FORMAT_UNDEFINED)) {
    return fail(errc::invalid_argument, "offscreen target needs an extent and attachment format");
  }
  auto target = std::make_unique<state>();
  target->ctx_ = &ctx;
  target->extent_ = config.extent_;
  std::vector<VkAttachmentDescription> attachments;
  std::vector<VkAttachmentReference> color_refs;
  std::vector<VkImageView> framebuffer_views;
  attachments.reserve(config.color_formats_.size() + 1);
  color_refs.reserve(config.color_formats_.size());
  framebuffer_views.reserve(config.color_formats_.size() + 1);

  for (VkFormat const format : config.color_formats_) {
    auto allocated = try_sync_wait_value(allocate_image(alloc,
      ::vkexec::image_create_info{
        .extent_ = VkExtent3D{ .width = config.extent_.width, .height = config.extent_.height, .depth = 1 },
        .format_ = format,
        .usage_ = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .queue_families_ = {} }));
    if (!allocated) { return fail(allocated); }
    target->colors_.push_back(std::move(*allocated));
    auto view = try_sync_wait_value(vma::factory::make_image_view(ctx, target->colors_.back()));
    if (!view) { return fail(view); }
    target->color_views_.push_back(std::move(*view));
    framebuffer_views.push_back(target->color_views_.back().handle());
    color_refs.push_back(VkAttachmentReference{
      .attachment = static_cast<std::uint32_t>(color_refs.size()),
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    });
    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkAttachmentDescription attachment{};
    attachment.format = format;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachments.push_back(attachment);
  }

  VkAttachmentReference depth_ref{};
  if (config.depth_format_ != VK_FORMAT_UNDEFINED) {
    auto allocated = try_sync_wait_value(allocate_image(alloc,
      ::vkexec::image_create_info{
        .extent_ = VkExtent3D{ .width = config.extent_.width, .height = config.extent_.height, .depth = 1 },
        .format_ = config.depth_format_,
        .usage_ = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
                  | (config.sample_depth_ ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) : 0U),
        .queue_families_ = {} }));
    if (!allocated) { return fail(allocated); }
    target->depth_.emplace(std::move(*allocated));
    auto view = try_sync_wait_value(vma::factory::make_image_view(ctx, *target->depth_));
    if (!view) { return fail(view); }
    target->depth_view_.emplace(std::move(*view));
    framebuffer_views.push_back(target->depth_view_->handle());
    depth_ref = VkAttachmentReference{
      .attachment = static_cast<std::uint32_t>(attachments.size()),
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkAttachmentDescription attachment{};
    attachment.format = config.depth_format_;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = config.sample_depth_ ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachments.push_back(attachment);
  }

  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = static_cast<std::uint32_t>(color_refs.size());
  subpass.pColorAttachments = color_refs.data();
  subpass.pDepthStencilAttachment = target->depth_.has_value() ? &depth_ref : nullptr;
  VkRenderPassCreateInfo pass_info{};
  pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  pass_info.attachmentCount = static_cast<std::uint32_t>(attachments.size());
  pass_info.pAttachments = attachments.data();
  pass_info.subpassCount = 1;
  pass_info.pSubpasses = &subpass;
  if (VkResult const created = vkCreateRenderPass(ctx.device(), &pass_info, nullptr, &target->pass_);
    created != VK_SUCCESS) {
    return fail(created, "vkCreateRenderPass failed for offscreen target");
  }
  VkFramebufferCreateInfo framebuffer_info{};
  framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
  framebuffer_info.renderPass = target->pass_;
  framebuffer_info.attachmentCount = static_cast<std::uint32_t>(framebuffer_views.size());
  framebuffer_info.pAttachments = framebuffer_views.data();
  framebuffer_info.width = config.extent_.width;
  framebuffer_info.height = config.extent_.height;
  framebuffer_info.layers = 1;
  if (VkResult const created = vkCreateFramebuffer(ctx.device(), &framebuffer_info, nullptr, &target->framebuffer_);
    created != VK_SUCCESS) {
    return fail(created, "vkCreateFramebuffer failed for offscreen target");
  }
  return offscreen_target{ std::move(target) };
}

auto offscreen_target::render_pass() const noexcept -> VkRenderPass { return state_->pass_; }
auto offscreen_target::framebuffer() const noexcept -> VkFramebuffer { return state_->framebuffer_; }
auto offscreen_target::extent() const noexcept -> VkExtent2D { return state_->extent_; }
auto offscreen_target::color_image(std::size_t index) const -> VkImage { return state_->colors_.at(index).handle(); }
auto offscreen_target::color_view(std::size_t index) const -> VkImageView
{ return state_->color_views_.at(index).handle(); }
auto offscreen_target::depth_image() const noexcept -> VkImage
{ return state_->depth_.has_value() ? state_->depth_->handle() : VK_NULL_HANDLE; }
auto offscreen_target::depth_view() const noexcept -> VkImageView
{ return state_->depth_view_.has_value() ? state_->depth_view_->handle() : VK_NULL_HANDLE; }
auto offscreen_target::clear_values() const -> std::vector<VkClearValue>
{
  std::vector<VkClearValue> clears(state_->colors_.size());
  for (VkClearValue &clear : clears) { clear.color = VkClearColorValue{ .float32 = { 0.0F, 0.0F, 0.0F, 1.0F } }; }
  if (state_->depth_.has_value()) {
    clears.push_back(VkClearValue{ .depthStencil = VkClearDepthStencilValue{ .depth = 1.0F, .stencil = 0 } });
  }
  return clears;
}

}// namespace vkexec::examples
