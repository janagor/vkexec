#include <vkexec_vma/image.hpp>

#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_core.h>

#include <cstdint>

namespace vkexec {
namespace {

  auto resolve_format(vma::image_create_info const &info) -> result<VkFormat>
  {
    // Defaults bias toward HDR storage / 32-bit depth when the caller leaves format unset.
    if (info.format_ != VK_FORMAT_UNDEFINED) { return info.format_; }
    switch (info.usage_) {
    case vma::image_usage::color_storage:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case vma::image_usage::depth:
      return VK_FORMAT_D32_SFLOAT;
    }
    return fail(errc::invalid_argument, "unknown image_usage");
  }

  auto usage_flags(vma::image_usage usage) -> result<VkImageUsageFlags>
  {
    switch (usage) {
    case vma::image_usage::color_storage:
      return static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT)
             | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
             | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
             | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    case vma::image_usage::depth:
      return VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
    return fail(errc::invalid_argument, "unknown image_usage");
  }

}// namespace

auto detail::make_image_factory::operator()() const -> result<::vkexec::vma::image>
{
  if (info_.width_ == 0 || info_.height_ == 0) {
    return fail(errc::invalid_argument, "vkexec::image extent must be > 0");
  }
  VKEXEC_TRY_ASSIGN(vk_format, resolve_format(info_));
  VKEXEC_TRY_ASSIGN(usg_flags, usage_flags(info_.usage_));
  return make_generic_image_factory{
    .allocator_ = allocator_,
    .info_ = { .extent_ = { .width = info_.width_, .height = info_.height_, .depth = 1 },
      .format_ = vk_format,
      .usage_ = usg_flags,
      .queue_families_ = {} },
  }();
}

auto detail::make_generic_image_factory::operator()() const -> result<::vkexec::vma::image>
{
  if (allocator_ == nullptr || allocator_->native_handle() == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "allocate_image requires a live allocator");
  }
  if (info_.extent_.width == 0 || info_.extent_.height == 0 || info_.extent_.depth == 0
      || info_.format_ == VK_FORMAT_UNDEFINED || info_.usage_ == 0 || info_.mip_levels_ == 0
      || info_.array_layers_ == 0) {
    return fail(errc::invalid_argument, "allocate_image requires an extent, format, usage, mips, and layers");
  }
  if (info_.sharing_mode_ == VK_SHARING_MODE_CONCURRENT && info_.queue_families_.size() < 2) {
    return fail(errc::invalid_argument, "concurrent image sharing requires at least two queue families");
  }

  // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
  VkImageCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  create_info.flags = info_.flags_;
  create_info.imageType = info_.type_;
  create_info.extent = info_.extent_;
  create_info.mipLevels = info_.mip_levels_;
  create_info.arrayLayers = info_.array_layers_;
  create_info.format = info_.format_;
  create_info.tiling = info_.tiling_;
  create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  create_info.usage = info_.usage_;
  create_info.samples = info_.samples_;
  create_info.sharingMode = info_.sharing_mode_;
  if (info_.sharing_mode_ == VK_SHARING_MODE_CONCURRENT) {
    create_info.queueFamilyIndexCount = static_cast<std::uint32_t>(info_.queue_families_.size());
    create_info.pQueueFamilyIndices = info_.queue_families_.data();
  }

  VmaAllocationCreateInfo allocation_info{};
  allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  VkImage image_handle{ VK_NULL_HANDLE };
  VmaAllocation allocation{ VK_NULL_HANDLE };
  VkResult const created =
    vmaCreateImage(allocator_->native_handle(), &create_info, &allocation_info, &image_handle, &allocation, nullptr);
  if (created != VK_SUCCESS) { return fail(created, "vmaCreateImage failed"); }
  auto const depth_stencil_bit = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
  auto const usage = (info_.usage_ & depth_stencil_bit) != VkImageUsageFlags{} ? vma::image_usage::depth
                                                                               : vma::image_usage::color_storage;
  return vma::image{ allocator_->native_handle(), image_handle, allocation, info_.format_, info_, usage, info_.usage_ };
}

vma::image::image(VmaAllocator allocator_handle,
  VkImage image_handle,
  VmaAllocation allocation,
  VkFormat format,
  ::vkexec::image_create_info const &info,
  vma::image_usage usage,
  VkImageUsageFlags usage_flags) noexcept
  : allocator_(allocator_handle), image_(image_handle), allocation_(allocation), format_(format),
    extent_{ .width = info.extent_.width, .height = info.extent_.height }, extent_3d_(info.extent_),
    mip_levels_(info.mip_levels_), array_layers_(info.array_layers_), type_(info.type_), samples_(info.samples_),
    flags_(info.flags_), usage_(usage), usage_flags_(usage_flags)
{}

vma::image::~image() { destroy(); }

vma::image::image(image &&other) noexcept
  : allocator_(other.allocator_), image_(other.image_), allocation_(other.allocation_), format_(other.format_),
    extent_(other.extent_), extent_3d_(other.extent_3d_), mip_levels_(other.mip_levels_),
    array_layers_(other.array_layers_), type_(other.type_), samples_(other.samples_), flags_(other.flags_),
    usage_(other.usage_), usage_flags_(other.usage_flags_)
{
  other.allocator_ = nullptr;
  other.image_ = VK_NULL_HANDLE;
  other.allocation_ = VK_NULL_HANDLE;
  other.usage_flags_ = 0;
}

auto vma::image::operator=(image &&other) noexcept -> image &
{
  if (this == &other) { return *this; }
  destroy();
  allocator_ = other.allocator_;
  image_ = other.image_;
  allocation_ = other.allocation_;
  format_ = other.format_;
  extent_ = other.extent_;
  extent_3d_ = other.extent_3d_;
  mip_levels_ = other.mip_levels_;
  array_layers_ = other.array_layers_;
  type_ = other.type_;
  samples_ = other.samples_;
  flags_ = other.flags_;
  usage_ = other.usage_;
  usage_flags_ = other.usage_flags_;
  other.allocator_ = nullptr;
  other.image_ = VK_NULL_HANDLE;
  other.allocation_ = VK_NULL_HANDLE;
  other.usage_flags_ = 0;
  return *this;
}

auto vma::image::destroy() noexcept -> void
{
  if (allocator_ != VK_NULL_HANDLE && image_ != VK_NULL_HANDLE) { vmaDestroyImage(allocator_, image_, allocation_); }
  allocator_ = VK_NULL_HANDLE;
  image_ = VK_NULL_HANDLE;
  allocation_ = VK_NULL_HANDLE;
  usage_flags_ = 0;
}

}// namespace vkexec
