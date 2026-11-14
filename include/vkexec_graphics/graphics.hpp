#ifndef VKEXEC_GRAPHICS_GRAPHICS_HPP
#define VKEXEC_GRAPHICS_GRAPHICS_HPP

//! \file
//! Owning graphics pipelines for compatible render passes.

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sender.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkexec {

namespace owned {
  class graphics_pipeline;
}// namespace owned

namespace detail {

  struct make_graphics_pipeline_spirv_factory
  {
    context *ctx_{};
    VkRenderPass render_pass_{ VK_NULL_HANDLE };
    graphics_pipeline_config cfg_{};
    std::vector<std::uint32_t> vertex_spirv_;
    std::vector<std::uint32_t> fragment_spirv_;
    std::vector<storage_binding> buffers_;

    [[nodiscard]] auto operator()() -> result<owned::graphics_pipeline>;
  };

  struct make_graphics_pipeline_glsl_factory
  {
    context *ctx_{};
    VkRenderPass render_pass_{ VK_NULL_HANDLE };
    graphics_pipeline_config cfg_{};
    std::string vertex_glsl_;
    std::string fragment_glsl_;
    std::vector<storage_binding> buffers_;

    [[nodiscard]] auto operator()() -> result<owned::graphics_pipeline>;
  };

  struct make_graphics_pipeline_resources_factory
  {
    context *ctx_{};
    VkRenderPass render_pass_{ VK_NULL_HANDLE };
    graphics_pipeline_config cfg_{};
    std::vector<std::uint32_t> vertex_spirv_;
    std::vector<std::uint32_t> fragment_spirv_;
    resource_table resources_;

    [[nodiscard]] auto operator()() -> result<owned::graphics_pipeline>;
  };

}// namespace detail

namespace factory {

  struct make_graphics_pipeline_t
  {

    //! Creates a graphics pipeline with storage buffers, images, or samplers.
    [[nodiscard]] auto operator()(context &ctx,
      VkRenderPass render_pass,
      graphics_pipeline_config cfg,
      std::span<std::uint32_t const> vertex_spirv,
      std::span<std::uint32_t const> fragment_spirv,
      resource_table resources) const
    {
      return ::vkexec::detail::defer_result(::vkexec::detail::make_graphics_pipeline_resources_factory{ .ctx_ = &ctx,
        .render_pass_ = render_pass,
        .cfg_ = cfg,
        .vertex_spirv_ = std::vector<std::uint32_t>(vertex_spirv.begin(), vertex_spirv.end()),
        .fragment_spirv_ = std::vector<std::uint32_t>(fragment_spirv.begin(), fragment_spirv.end()),
        .resources_ = std::move(resources) });
    }

    /**
     * Creates a graphics pipeline from SPIR-V with an explicit config.
     *
     * @param ctx Context that owns the device.
     * @param render_pass Compatible render pass (typically from `presenter`).
     * @param cfg Topology, blending, clears, depth, mesh vertex layout.
     * @param vertex_spirv Vertex shader SPIR-V.
     * @param fragment_spirv Fragment shader SPIR-V.
     * @param buffers Optional storage buffers bound as descriptors.
     */
    [[nodiscard]] auto operator()(context &ctx,
      VkRenderPass render_pass,
      graphics_pipeline_config cfg,
      std::span<std::uint32_t const> vertex_spirv,
      std::span<std::uint32_t const> fragment_spirv,
      std::span<storage_binding const> buffers = {}) const
    {
      return ::vkexec::detail::defer_result(::vkexec::detail::make_graphics_pipeline_spirv_factory{ .ctx_ = &ctx,
        .render_pass_ = render_pass,
        .cfg_ = cfg,
        .vertex_spirv_ = std::vector<std::uint32_t>(vertex_spirv.begin(), vertex_spirv.end()),
        .fragment_spirv_ = std::vector<std::uint32_t>(fragment_spirv.begin(), fragment_spirv.end()),
        .buffers_ = std::vector<storage_binding>(buffers.begin(), buffers.end()) });
    }

    //! Creates a graphics pipeline from SPIR-V with default config.
    [[nodiscard]] auto operator()(context &ctx,
      VkRenderPass render_pass,
      std::span<std::uint32_t const> vertex_spirv,
      std::span<std::uint32_t const> fragment_spirv,
      std::span<storage_binding const> buffers = {}) const
    { return (*this)(ctx, render_pass, graphics_pipeline_config{}, vertex_spirv, fragment_spirv, buffers); }

    //! Creates a graphics pipeline by compiling GLSL with an explicit config.
    [[nodiscard]] auto operator()(context &ctx,
      VkRenderPass render_pass,
      graphics_pipeline_config cfg,
      std::string_view vertex_glsl,
      std::string_view fragment_glsl,
      std::span<storage_binding const> buffers = {}) const
    {
      return ::vkexec::detail::defer_result(::vkexec::detail::make_graphics_pipeline_glsl_factory{ .ctx_ = &ctx,
        .render_pass_ = render_pass,
        .cfg_ = cfg,
        .vertex_glsl_ = std::string{ vertex_glsl },
        .fragment_glsl_ = std::string{ fragment_glsl },
        .buffers_ = std::vector<storage_binding>(buffers.begin(), buffers.end()) });
    }

    //! Creates a graphics pipeline by compiling GLSL with default config.
    [[nodiscard]] auto operator()(context &ctx,
      VkRenderPass render_pass,
      std::string_view vertex_glsl,
      std::string_view fragment_glsl,
      std::span<storage_binding const> buffers = {}) const
    { return (*this)(ctx, render_pass, graphics_pipeline_config{}, vertex_glsl, fragment_glsl, buffers); }

    //! Creates a graphics pipeline through an extension-owned descriptor strategy tag.
    template<class Strategy, class Desc>
    [[nodiscard]] auto operator()(Strategy strategy,
      context &ctx,
      std::span<std::uint32_t const> vertex_spirv,
      std::span<std::uint32_t const> fragment_spirv,
      Desc const &desc) const
    { return create_graphics_pipeline(strategy, ctx, vertex_spirv, fragment_spirv, desc); }

    //! Compiles GLSL and creates a graphics pipeline through an extension-owned strategy tag.
    template<class Strategy, class Desc>
    [[nodiscard]] auto operator()(Strategy strategy,
      context &ctx,
      std::string_view vertex_glsl,
      std::string_view fragment_glsl,
      Desc const &desc,
      std::string_view vertex_name = "vkexec.vert",
      std::string_view fragment_name = "vkexec.frag") const
    { return create_graphics_pipeline(strategy, ctx, vertex_glsl, fragment_glsl, desc, vertex_name, fragment_name); }
  };

  inline constexpr make_graphics_pipeline_t make_graphics_pipeline{};

}// namespace factory

/**
 * Graphics pipeline built from precompiled SPIR-V or GLSL source strings.
 *
 * Thin owning wrapper over `handles::graphics_pipeline` plus an optional retained
 * descriptor set for resources passed at create time. Use `draw` / `record_draw`
 * with a render pass compatible with the pipeline.
 *
 * @see presenter, mesh, draw, create, factory::make_graphics_pipeline
 */
namespace owned {

  class graphics_pipeline
  {
  public:
    //! Owning factory used after `create` + optional set install.
    [[nodiscard]] static auto make(context &ctx,
      std::unique_ptr<handles::graphics_pipeline> pipeline_resources,
      VkDescriptorSet set = VK_NULL_HANDLE,
      resource_table table = {}) -> graphics_pipeline
    {
      graphics_pipeline pipe{ &ctx, std::move(pipeline_resources) };
      pipe.descriptor_set_ = set;
      pipe.resources_table_ = std::move(table);
      return pipe;
    }

    //! Compatibility overload for storage-buffer-only callers.
    [[nodiscard]] static auto make(context &ctx,
      std::unique_ptr<handles::graphics_pipeline> resources,
      VkDescriptorSet set,
      std::vector<storage_binding> const &buffers) -> graphics_pipeline
    {
      std::vector<resource_binding> entries;
      entries.reserve(buffers.size());
      std::ranges::transform(
        buffers, std::back_inserter(entries), [](storage_binding const &buffer) -> resource_binding {
          return resource_binding{ .slot_ = buffer.binding_,
            .resource_ = buffer_resource(buffer.buffer_, buffer.byte_size_) };
        });
      return make(ctx, std::move(resources), set, resource_table{ std::move(entries) });
    }

    ~graphics_pipeline() { reset(); }

    graphics_pipeline(graphics_pipeline const &) = delete;
    auto operator=(graphics_pipeline const &) -> graphics_pipeline & = delete;

    graphics_pipeline(graphics_pipeline &&other) noexcept
      : ctx_(std::exchange(other.ctx_, nullptr)), resources_(std::move(other.resources_)),
        descriptor_set_(std::exchange(other.descriptor_set_, VK_NULL_HANDLE)),
        resources_table_(std::move(other.resources_table_))
    {}

    auto operator=(graphics_pipeline &&other) noexcept -> graphics_pipeline &
    {
      if (this == &other) { return *this; }
      reset();
      ctx_ = std::exchange(other.ctx_, nullptr);
      resources_ = std::move(other.resources_);
      descriptor_set_ = std::exchange(other.descriptor_set_, VK_NULL_HANDLE);
      resources_table_ = std::move(other.resources_table_);
      return *this;
    }

    //! Mutable owned Vulkan resources for this pipeline.
    [[nodiscard]] auto resources() noexcept -> handles::graphics_pipeline & { return *resources_; }
    //! Const owned Vulkan resources for this pipeline.
    [[nodiscard]] auto resources() const noexcept -> handles::graphics_pipeline const & { return *resources_; }

    //! Vulkan pipeline handle.
    [[nodiscard]] auto pipeline() const noexcept -> VkPipeline { return resources_->pipeline_; }
    //! Config used at creation.
    [[nodiscard]] auto config() const noexcept -> graphics_pipeline_config const & { return resources_->cfg_; }

    //! Builds a `graphics_bind` for recording with the retained descriptor set.
    [[nodiscard]] auto bind() const -> graphics_bind
    { return bind_graphics(*resources_, descriptor_set_, resources_table_); }

    /**
     * Requires a recording command buffer and an active compatible render pass.
     * The render pass and command buffer remain open.
     */
    auto record_draw(VkCommandBuffer cmd, VkExtent2D extent, std::uint32_t vertex_count) const -> void;

    //! Records a mesh draw in an active render pass; both remain open.
    auto record_draw(VkCommandBuffer cmd, VkExtent2D extent, mesh_draw const &drawn) const -> void;

    /**
     * Requires a recording command buffer with no active render pass. Begins a
     * render pass, records a non-indexed draw, and ends the pass. `cmd` remains recording.
     */
    auto record_pass(VkCommandBuffer cmd,
      VkRenderPass render_pass,
      VkFramebuffer framebuffer,
      VkExtent2D extent,
      std::uint32_t vertex_count) const -> void;

    //! Records a mesh draw in a complete render pass; `cmd` remains recording.
    auto record_pass(VkCommandBuffer cmd,
      VkRenderPass render_pass,
      VkFramebuffer framebuffer,
      VkExtent2D extent,
      mesh_draw const &drawn) const -> void;

  private:
    graphics_pipeline(context *ctx, std::unique_ptr<handles::graphics_pipeline> resources) noexcept
      : ctx_(ctx), resources_(std::move(resources))
    {}

    auto reset() noexcept -> void;

    context *ctx_{ nullptr };
    std::unique_ptr<handles::graphics_pipeline> resources_;
    VkDescriptorSet descriptor_set_{ VK_NULL_HANDLE };
    resource_table resources_table_;
  };

}// namespace owned

}// namespace vkexec

#include <vkexec_graphics/pass.hpp>

#endif// VKEXEC_GRAPHICS_GRAPHICS_HPP
