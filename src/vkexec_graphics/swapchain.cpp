#include "vkexec/detail/test_vulkan_dispatch.hpp"
#include <vkexec_graphics/swapchain.hpp>

#include <vkexec/context.hpp>
#include <vkexec/detail/vk_bootstrap_error.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>

#include <VkBootstrap.h>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vkexec {

struct owned::swapchain::impl
{
  vkb::Swapchain swapchain_{};
};

owned::swapchain::swapchain() = default;

auto owned::swapchain::handle() const noexcept -> VkSwapchainKHR
{ return impl_ ? impl_->swapchain_.swapchain : VK_NULL_HANDLE; }

auto detail::make_swapchain_factory::operator()() const -> result<::vkexec::owned::swapchain>
{
  if (ctx_->device() == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "swapchain requires a VkDevice"); }
  if (info_.surface_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "swapchain requires a VkSurfaceKHR"); }
  if (ctx_->present_queue() == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "swapchain requires a present queue");
  }

  ::vkexec::owned::swapchain created;
  created.ctx_ = ctx_;
  created.surface_ = info_.surface_;
  created.preferred_format_ = info_.preferred_format_;
  created.preferred_color_space_ = info_.preferred_color_space_;
  created.present_mode_ = info_.present_mode_;
  created.create_flags_ = info_.flags_;
  if (auto created_swapchain = created.create_or_recreate(info_.width_, info_.height_); !created_swapchain) {
    return fail(created_swapchain);
  }
  return created;
}

owned::swapchain::~swapchain() { destroy(); }

owned::swapchain::swapchain(swapchain &&other) noexcept
  : ctx_(other.ctx_), surface_(other.surface_), preferred_format_(other.preferred_format_),
    preferred_color_space_(other.preferred_color_space_), present_mode_(other.present_mode_),
    create_flags_(other.create_flags_), impl_(std::move(other.impl_)), format_(other.format_), extent_(other.extent_),
    images_(std::move(other.images_)), views_(std::move(other.views_))
{
  other.ctx_ = nullptr;
  other.surface_ = VK_NULL_HANDLE;
}

auto owned::swapchain::operator=(swapchain &&other) noexcept -> swapchain &
{
  if (this == &other) { return *this; }
  destroy();
  ctx_ = other.ctx_;
  surface_ = other.surface_;
  preferred_format_ = other.preferred_format_;
  preferred_color_space_ = other.preferred_color_space_;
  present_mode_ = other.present_mode_;
  create_flags_ = other.create_flags_;
  impl_ = std::move(other.impl_);
  format_ = other.format_;
  extent_ = other.extent_;
  images_ = std::move(other.images_);
  views_ = std::move(other.views_);
  other.ctx_ = nullptr;
  other.surface_ = VK_NULL_HANDLE;
  return *this;
}

auto owned::swapchain::recreate(std::uint32_t width, std::uint32_t height) -> status
{ return create_or_recreate(width, height); }

auto owned::swapchain::acquire_next_image(VkSemaphore image_available, std::uint64_t timeout)
  -> result<std::optional<std::uint32_t>>
{
  if (ctx_ == nullptr || handle() == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "owned::swapchain::acquire_next_image on empty swapchain");
  }

  std::uint32_t image_index = 0;
  VkResult const result =
    vkAcquireNextImageKHR(ctx_->device(), handle(), timeout, image_available, VK_NULL_HANDLE, &image_index);
  if (result == VK_ERROR_OUT_OF_DATE_KHR) { return std::optional<std::uint32_t>{}; }
  if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) { return fail(result, "vkAcquireNextImageKHR failed"); }
  // VK_SUBOPTIMAL_KHR still acquires an image and signals image_available.
  return image_index;
}

auto owned::swapchain::present(std::uint32_t image_index,
  std::span<VkSemaphore const> wait_semaphores,
  present_options options) -> result<bool>
{
  if (ctx_ == nullptr || handle() == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "owned::swapchain::present on empty swapchain");
  }

  VkPresentInfoKHR present_info{};
  present_info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  present_info.pNext = options.p_next_;
  present_info.waitSemaphoreCount = static_cast<std::uint32_t>(wait_semaphores.size());
  present_info.pWaitSemaphores = wait_semaphores.empty() ? nullptr : wait_semaphores.data();
  present_info.swapchainCount = 1;
  auto *const swapchain_handle = handle();
  present_info.pSwapchains = &swapchain_handle;
  present_info.pImageIndices = &image_index;

  auto const lock = ctx_->lock_queue(ctx_->present_queue());
  VkResult const result = detail::dispatch_queue_present(ctx_->present_queue(), &present_info);
  if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) { return false; }
  if (result != VK_SUCCESS) { return fail(result, "vkQueuePresentKHR failed"); }
  return true;
}

auto owned::swapchain::create_or_recreate(std::uint32_t width, std::uint32_t height) -> status
{
  if (width == 0 || height == 0) { return fail(errc::invalid_argument, "swapchain extent must be > 0"); }

  destroy_views();
  images_.clear();

  vkb::Swapchain const old_swapchain = impl_ ? impl_->swapchain_ : vkb::Swapchain{};
  auto builder =
    vkb::SwapchainBuilder{
      ctx_->physical_device(), ctx_->device(), surface_, ctx_->graphics_queue_family(), ctx_->present_queue_family()
    }
      .set_desired_format({ .format = preferred_format_, .colorSpace = preferred_color_space_ })
      .set_desired_present_mode(present_mode_)
      .set_desired_extent(width, height)
      .set_create_flags(static_cast<VkSwapchainCreateFlagBitsKHR>(create_flags_))
      .set_old_swapchain(old_swapchain);

  auto const built = builder.build();
  if (!built) { return fail(detail::make_error_from_vkb(built, "vk-bootstrap SwapchainBuilder")); }
  if (!impl_) { impl_ = std::make_unique<impl>(); }
  impl_->swapchain_ = built.value();
  if (old_swapchain.swapchain != VK_NULL_HANDLE) { vkb::destroy_swapchain(old_swapchain); }

  format_ = impl_->swapchain_.image_format;
  extent_ = impl_->swapchain_.extent;

  auto const got_images = impl_->swapchain_.get_images();
  if (!got_images) { return fail(detail::make_error_from_vkb(got_images, "vk-bootstrap Swapchain::get_images")); }
  images_ = got_images.value();

  auto const got_views = impl_->swapchain_.get_image_views();
  if (!got_views) { return fail(detail::make_error_from_vkb(got_views, "vk-bootstrap Swapchain::get_image_views")); }
  views_ = got_views.value();
  return {};
}

auto owned::swapchain::destroy_views() noexcept -> void
{
  if (ctx_ == nullptr || handle() == VK_NULL_HANDLE || views_.empty()) {
    views_.clear();
    return;
  }
  impl_->swapchain_.destroy_image_views(views_);
  views_.clear();
}

auto owned::swapchain::destroy() noexcept -> void
{
  destroy_views();
  images_.clear();
  if (handle() != VK_NULL_HANDLE) {
    vkb::destroy_swapchain(impl_->swapchain_);
    impl_.reset();
  }
  ctx_ = nullptr;
  surface_ = VK_NULL_HANDLE;
}

}// namespace vkexec
