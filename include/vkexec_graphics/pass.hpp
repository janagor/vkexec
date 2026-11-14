#ifndef VKEXEC_GRAPHICS_PASS_HPP
#define VKEXEC_GRAPHICS_PASS_HPP

//! \file
//! Graphics draw steps for ordered command recording.

#include <vkexec/pass.hpp>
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

//! Render-pass handles and extent for a graphics pass.
struct graphics_target
{
  VkRenderPass render_pass_{ VK_NULL_HANDLE };
  VkFramebuffer framebuffer_{ VK_NULL_HANDLE };
  VkExtent2D extent_{};
};

namespace detail {

  template<class Draw> struct graphics_pass_step
  {
    graphics_target target_;
    graphics_bind bind_;
    Draw draw_;

    auto record(context & /*ctx*/, VkCommandBuffer cmd, pass_cleanup & /*cleanup*/) -> status
    {
      record_draw_pass(cmd, target_.render_pass_, target_.framebuffer_, target_.extent_, bind_.config_, bind_, draw_);
      return {};
    }
  };

  template<class Draw>
  using graphics_pass_closure = expr_closure<raw_pass_step_t, raw_pass_step_data<graphics_pass_step<Draw>>>;

}// namespace detail

//! Adds a graphics draw using the target render pass and framebuffer.
[[nodiscard]] inline auto graphics_pass(graphics_target target, graphics_bind bind, std::uint32_t vertex_count)
  -> detail::graphics_pass_closure<std::uint32_t>
{
  return make_pass_adaptor(detail::graphics_pass_step<std::uint32_t>{
    .target_ = std::move(target), .bind_ = std::move(bind), .draw_ = vertex_count });
}

//! Adds an indexed graphics draw; the caller supplies resource synchronization.
[[nodiscard]] inline auto graphics_pass(graphics_target target, graphics_bind bind, mesh_draw draw)
  -> detail::graphics_pass_closure<mesh_draw>
{
  return make_pass_adaptor(
    detail::graphics_pass_step<mesh_draw>{ .target_ = std::move(target), .bind_ = std::move(bind), .draw_ = draw });
}

}// namespace vkexec

#endif// VKEXEC_GRAPHICS_PASS_HPP
