#ifndef VKEXEC_GRAPHICS_PASS_HPP
#define VKEXEC_GRAPHICS_PASS_HPP

//! \file
//! Graphics draw steps with inferred attachment and mesh resource uses.

#include <vkexec/pass.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace vkexec {

//! One framebuffer attachment. Access includes loadOp, depth testing, and blending reads.
//! The caller supplies the render pass's finalLayout; graph-entry layout is independent.
struct graphics_attachment
{
  VkImage image_{ VK_NULL_HANDLE };
  VkImageSubresourceRange range_{};
  //! Layout before the first graph use.
  VkImageLayout initial_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
  //! VkAttachmentDescription::initialLayout, before the render pass's implicit transition.
  std::optional<VkImageLayout> render_pass_initial_layout_;
  //! VkAttachmentDescription::finalLayout, established by vkCmdEndRenderPass.
  VkImageLayout final_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
  //! Includes render-pass load and blending reads when applicable.
  resource_access access_{ resource_access::write };
};

//! Render-pass handles and the underlying images touched by one framebuffer.
struct graphics_target
{
  VkRenderPass render_pass_{ VK_NULL_HANDLE };
  VkFramebuffer framebuffer_{ VK_NULL_HANDLE };
  VkExtent2D extent_{};
  std::vector<graphics_attachment> colors_;
  std::optional<graphics_attachment> depth_;
};

namespace detail {

  [[nodiscard]] inline auto declare_graphics_attachment(resource_state_tracker &tracker,
    graphics_attachment const &attachment,
    image_usage usage,
    std::size_t step,
    queue_ref queue) -> status
  {
    if (!attachment.render_pass_initial_layout_ || attachment.final_layout_ == VK_IMAGE_LAYOUT_UNDEFINED) {
      return fail(errc::invalid_argument, "graphics attachment requires render-pass initial and final layouts");
    }
    auto const use = image_use{ .image_ = attachment.image_,
      .range_ = attachment.range_,
      .usage_ = usage,
      .access_ = attachment.access_,
      .initial_layout_ = attachment.initial_layout_,
      .final_layout_ = attachment.final_layout_ };
    return tracker.use_attachment(use, *attachment.render_pass_initial_layout_, step, queue.family_, queue.queue_);
  }

  template<class Draw> struct graphics_pass_step
  {
    graphics_target target_;
    graphics_bind bind_;
    Draw draw_;

    [[nodiscard]] auto has_resource_declarations() const noexcept -> bool
    {
      if (bind_.metadata_ != resource_metadata_state::complete
          || target_.colors_.size() != bind_.config_.color_attachment_count_
          || (bind_.config_.depth_test_ && !target_.depth_)) {
        return false;
      }
      return std::ranges::all_of(target_.colors_,
               [](graphics_attachment const &color) -> bool {
                 return color.render_pass_initial_layout_ && color.final_layout_ != VK_IMAGE_LAYOUT_UNDEFINED;
               })
             && (!target_.depth_
                 || (target_.depth_->render_pass_initial_layout_
                     && target_.depth_->final_layout_ != VK_IMAGE_LAYOUT_UNDEFINED));
    }

    auto declare_resources(resource_state_tracker &tracker, std::size_t step, queue_ref queue) const -> status
    {
      if (bind_.metadata_ != resource_metadata_state::complete) {
        return fail(errc::invalid_argument, "graphics binding lacks resource or layout metadata");
      }
      if (target_.colors_.size() != bind_.config_.color_attachment_count_) {
        return fail(errc::invalid_argument, "graphics target color images must match the pipeline attachment count");
      }
      if (bind_.config_.depth_test_ && !target_.depth_) {
        return fail(errc::invalid_argument, "depth-tested graphics pass requires depth attachment metadata");
      }
      VKEXEC_TRY(declare_bound_resources(tracker, step, queue));
      VKEXEC_TRY(declare_attachments(tracker, step, queue));
      VKEXEC_TRY(declare_mesh_resources(tracker, step, queue));
      return {};
    }

    auto declare_bound_resources(resource_state_tracker &tracker, std::size_t step, queue_ref queue) const -> status
    {
      for (auto const &image : bind_.images_) { VKEXEC_TRY(tracker.use(image, step, queue.family_, queue.queue_)); }
      for (auto const &buffer : bind_.buffers_) { VKEXEC_TRY(tracker.use(buffer, step, queue.family_, queue.queue_)); }
      return {};
    }

    auto declare_attachments(resource_state_tracker &tracker, std::size_t step, queue_ref queue) const -> status
    {
      for (auto const &color : target_.colors_) {
        VKEXEC_TRY(declare_graphics_attachment(tracker, color, image_usage::color_attachment, step, queue));
      }
      if (target_.depth_) {
        VKEXEC_TRY(declare_graphics_attachment(tracker, *target_.depth_, image_usage::depth_attachment, step, queue));
      }
      return {};
    }

    auto declare_mesh_resources(resource_state_tracker &tracker, std::size_t step, queue_ref queue) const -> status
    {
      if constexpr (std::same_as<Draw, mesh_draw>) {
        VKEXEC_TRY(tracker.use(read(draw_.vertex_buffer_, buffer_usage::vertex), step, queue.family_, queue.queue_));
        VKEXEC_TRY(tracker.use(read(draw_.index_buffer_, buffer_usage::index), step, queue.family_, queue.queue_));
      }
      return {};
    }

    auto record(context & /*ctx*/, VkCommandBuffer cmd, pass_cleanup & /*cleanup*/) -> status
    {
      record_draw_pass(cmd, target_.render_pass_, target_.framebuffer_, target_.extent_, bind_.config_, bind_, draw_);
      return {};
    }
  };

  template<class Draw>
  using graphics_pass_closure = expr_closure<raw_pass_step_t, raw_pass_step_data<graphics_pass_step<Draw>>>;

}// namespace detail

//! Adds a graphics draw. Bind descriptor metadata and target attachments are required.
[[nodiscard]] inline auto graphics_pass(graphics_target target, graphics_bind bind, std::uint32_t vertex_count)
  -> detail::graphics_pass_closure<std::uint32_t>
{
  return make_pass_adaptor(detail::graphics_pass_step<std::uint32_t>{
    .target_ = std::move(target), .bind_ = std::move(bind), .draw_ = vertex_count });
}

//! Adds an indexed graphics draw with inferred vertex and index buffer reads.
[[nodiscard]] inline auto graphics_pass(graphics_target target, graphics_bind bind, mesh_draw draw)
  -> detail::graphics_pass_closure<mesh_draw>
{
  return make_pass_adaptor(
    detail::graphics_pass_step<mesh_draw>{ .target_ = std::move(target), .bind_ = std::move(bind), .draw_ = draw });
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_PASS_HPP
