#include <vkexec_tools/spirv_compile.hpp>

#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>
#include <string_view>

namespace vkexec {

auto create(context &ctx, std::string_view glsl, layout_desc const &desc, std::string_view name)
  -> result<handles::compute_pipeline>
{
  if (glsl.empty()) { return fail(errc::invalid_argument, "create requires non-empty GLSL"); }
  VKEXEC_TRY_ASSIGN(spirv, compile_glsl_to_spirv(glsl, name, shader_kind::compute, ctx.api_version()));
  return create(ctx, spirv, desc);
}

auto detail::make_compute_pipeline_glsl_factory::operator()() const -> result<::vkexec::owned::compute_pipeline>
{
  VKEXEC_TRY_ASSIGN(owned, create(*ctx_, glsl_, desc_, name_));
  return owned::compute_pipeline::make(*ctx_, std::make_unique<handles::compute_pipeline>(owned));
}

auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::string_view vertex_glsl,
  std::string_view fragment_glsl,
  std::uint32_t storage_binding_count) -> result<handles::graphics_pipeline>
{
  if (vertex_glsl.empty() || fragment_glsl.empty()) {
    return fail(errc::invalid_argument, "create requires non-empty GLSL");
  }
  VKEXEC_TRY_ASSIGN(
    vert_spirv, compile_glsl_to_spirv(vertex_glsl, "vkexec.vert", shader_kind::vertex, ctx.api_version()));
  VKEXEC_TRY_ASSIGN(
    frag_spirv, compile_glsl_to_spirv(fragment_glsl, "vkexec.frag", shader_kind::fragment, ctx.api_version()));
  return create(ctx, render_pass, cfg, vert_spirv, frag_spirv, storage_binding_count);
}

auto detail::make_graphics_pipeline_glsl_factory::operator()() -> result<::vkexec::owned::graphics_pipeline>
{
  VKEXEC_TRY_ASSIGN(gfx_resources,
    create(*ctx_, render_pass_, cfg_, vertex_glsl_, fragment_glsl_, static_cast<std::uint32_t>(buffers_.size())));
  VkDescriptorSet set = VK_NULL_HANDLE;
  if (!buffers_.empty()) {
    auto bound = bind_graphics_storage(*ctx_, gfx_resources, buffers_);
    if (!bound) {
      destroy(*ctx_, gfx_resources);
      return fail(bound);
    }
    set = bound->set_;
  }
  return ::vkexec::owned::graphics_pipeline::make(
    *ctx_, std::make_unique<handles::graphics_pipeline>(gfx_resources), set, buffers_);
}

}// namespace vkexec
