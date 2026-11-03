#include <vkexec_extensions/dynamic_rendering/rendering.hpp>

#include <vkexec/error.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <vector>

namespace vkexec {

auto cmd_begin_rendering(VkCommandBuffer cmd, rendering_info const &info) -> status
{
  if (cmd == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "cmd_begin_rendering requires a command buffer"); }
  if (info.extent_.width == 0 || info.extent_.height == 0) {
    return fail(errc::invalid_argument, "cmd_begin_rendering requires a non-zero extent");
  }
  if (info.color_.empty() && info.depth_ == nullptr) {
    return fail(errc::invalid_argument, "cmd_begin_rendering requires at least one attachment");
  }

  std::vector<VkRenderingAttachmentInfo> color_infos;
  color_infos.reserve(info.color_.size());
  for (color_attachment const &attachment : info.color_) {
    if (attachment.view_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "color attachment view is null"); }
    VkRenderingAttachmentInfo color{};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = attachment.view_;
    color.imageLayout = attachment.layout_;
    color.loadOp = attachment.load_op_;
    color.storeOp = attachment.store_op_;
    color.clearValue = attachment.clear_;
    color_infos.push_back(color);
  }

  VkRenderingAttachmentInfo depth_info{};
  depth_info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  if (info.depth_ != nullptr) {
    if (info.depth_->view_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "depth attachment view is null"); }
    depth_info.imageView = info.depth_->view_;
    depth_info.imageLayout = info.depth_->layout_;
    depth_info.loadOp = info.depth_->load_op_;
    depth_info.storeOp = info.depth_->store_op_;
    depth_info.clearValue = info.depth_->clear_;
  }

  VkRenderingInfo rendering{};
  rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  rendering.flags = info.flags_;
  rendering.renderArea.offset = info.offset_;
  rendering.renderArea.extent = info.extent_;
  rendering.layerCount = info.layer_count_ == 0 ? 1U : info.layer_count_;
  rendering.colorAttachmentCount = static_cast<std::uint32_t>(color_infos.size());
  rendering.pColorAttachments = color_infos.empty() ? nullptr : color_infos.data();
  rendering.pDepthAttachment = info.depth_ != nullptr ? &depth_info : nullptr;

  vkCmdBeginRendering(cmd, &rendering);
  return {};
}

auto cmd_end_rendering(VkCommandBuffer cmd) -> status
{
  if (cmd == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "cmd_end_rendering requires a command buffer"); }
  vkCmdEndRendering(cmd);
  return {};
}

}// namespace vkexec
