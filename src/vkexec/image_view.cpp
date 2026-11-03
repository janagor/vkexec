#include <vkexec/image_view.hpp>

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec {
auto detail::make_image_view_factory::operator()() const -> result<::vkexec::owned::image_view>
{
  if (ctx_->device() == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "image_view requires a VkDevice"); }
  if (image_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "image_view requires a valid image"); }
  if (info_.format_ == VK_FORMAT_UNDEFINED || info_.range_.aspectMask == 0 || info_.range_.levelCount == 0
      || info_.range_.layerCount == 0) {
    return fail(errc::invalid_argument, "image_view requires a format and nonempty subresource range");
  }

  VkImageViewCreateInfo view_info{};
  view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_info.image = image_;
  view_info.viewType = info_.type_;
  view_info.format = info_.format_;
  view_info.components = info_.components_;
  view_info.subresourceRange = info_.range_;

  VkImageView view{ VK_NULL_HANDLE };
  VkResult const create_result = vkCreateImageView(ctx_->device(), &view_info, nullptr, &view);
  if (create_result != VK_SUCCESS) { return fail(create_result, "vkCreateImageView failed"); }
  return ::vkexec::owned::image_view{ ctx_, view };
}

owned::image_view::image_view(context *ctx, VkImageView view) noexcept : ctx_(ctx), view_(view) {}

owned::image_view::~image_view() { destroy(); }

owned::image_view::image_view(image_view &&other) noexcept : ctx_(other.ctx_), view_(other.view_)
{
  other.ctx_ = nullptr;
  other.view_ = VK_NULL_HANDLE;
}

auto owned::image_view::operator=(image_view &&other) noexcept -> image_view &
{
  if (this == &other) { return *this; }
  destroy();
  ctx_ = other.ctx_;
  view_ = other.view_;
  other.ctx_ = nullptr;
  other.view_ = VK_NULL_HANDLE;
  return *this;
}

auto owned::image_view::destroy() noexcept -> void
{
  if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE && view_ != VK_NULL_HANDLE) {
    vkDestroyImageView(ctx_->device(), view_, nullptr);
  }
  ctx_ = nullptr;
  view_ = VK_NULL_HANDLE;
}

}// namespace vkexec
