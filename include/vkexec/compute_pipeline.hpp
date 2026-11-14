#ifndef VKEXEC_COMPUTE_PIPELINE_HPP
#define VKEXEC_COMPUTE_PIPELINE_HPP

//! \file
//! Owning compute pipelines and helpers that build `compute_pass` closures.

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/push.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/sender.hpp>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkexec {

namespace owned {
  class compute_pipeline;
}// namespace owned

struct bound_compute_pipeline;

namespace detail {

  struct make_compute_pipeline_spirv_factory
  {
    context *ctx_;
    std::vector<std::uint32_t> spirv_;
    layout_desc desc_;

    [[nodiscard]] auto operator()() const -> result<owned::compute_pipeline>;
  };

  struct make_compute_pipeline_glsl_factory
  {
    context *ctx_;
    std::string glsl_;
    layout_desc desc_;
    std::string name_;

    [[nodiscard]] auto operator()() const -> result<owned::compute_pipeline>;
  };

  struct allocate_set_factory
  {
    owned::compute_pipeline const *pipe_;

    [[nodiscard]] auto operator()() const -> result<VkDescriptorSet>;
  };

  struct update_set_factory
  {
    owned::compute_pipeline const *pipe_;
    VkDescriptorSet set_;
    std::vector<storage_binding> buffers_;

    [[nodiscard]] auto operator()() const -> status;
  };

  struct bind_storage_factory
  {
    owned::compute_pipeline const *pipe_;
    std::vector<storage_binding> buffers_;

    [[nodiscard]] auto operator()() const -> result<bound_compute_pipeline>;
  };

  struct bind_resources_factory
  {
    owned::compute_pipeline const *pipe_;
    resource_table resources_;

    [[nodiscard]] auto operator()() const -> result<bound_compute_pipeline>;
  };

  struct update_resources_factory
  {
    owned::compute_pipeline const *pipe_;
    VkDescriptorSet set_;
    resource_table resources_;

    [[nodiscard]] auto operator()() const -> status;
  };

}// namespace detail

namespace factory {

  struct make_compute_pipeline_t
  {

    /**
     * Creates a pipeline from existing SPIR-V words.
     *
     * @param ctx Context whose device creates the Vulkan objects.
     * @param spirv SPIR-V words for the compute shader.
     * @param desc Descriptor and push-constant layout.
     */
    [[nodiscard]] auto operator()(context &ctx, std::span<std::uint32_t const> spirv, layout_desc const &desc) const
    {
      return ::vkexec::detail::defer_result(::vkexec::detail::make_compute_pipeline_spirv_factory{
        .ctx_ = &ctx, .spirv_ = std::vector<std::uint32_t>(spirv.begin(), spirv.end()), .desc_ = desc });
    }

    /**
     * Compiles `glsl` to SPIR-V then creates a pipeline.
     *
     * @param ctx Context whose device creates the Vulkan objects.
     * @param glsl Compute shader GLSL source.
     * @param desc Descriptor and push-constant layout.
     * @param name Debug name for the compiler.
     */
    [[nodiscard]] auto operator()(context &ctx,
      std::string_view glsl,
      layout_desc const &desc,
      std::string_view name = "vkexec.comp") const
    {
      return ::vkexec::detail::defer_result(::vkexec::detail::make_compute_pipeline_glsl_factory{
        .ctx_ = &ctx, .glsl_ = std::string{ glsl }, .desc_ = desc, .name_ = std::string{ name } });
    }

    //! Creates a pipeline through an extension-owned descriptor strategy tag.
    template<class Strategy, class Desc>
    [[nodiscard]] auto
      operator()(Strategy strategy, context &ctx, std::span<std::uint32_t const> spirv, Desc const &desc) const
    { return create_compute_pipeline(strategy, ctx, spirv, desc); }

    //! Compiles GLSL and creates a pipeline through an extension-owned descriptor strategy tag.
    template<class Strategy, class Desc>
    [[nodiscard]] auto operator()(Strategy strategy,
      context &ctx,
      std::string_view glsl,
      Desc const &desc,
      std::string_view name = "vkexec.comp") const
    { return create_compute_pipeline(strategy, ctx, glsl, desc, name); }
  };

  inline constexpr make_compute_pipeline_t make_compute_pipeline{};

}// namespace factory

/**
 * Move-only compute pipeline built from SPIR-V or GLSL.
 *
 * Owns shader module, layouts, pipeline, and descriptor pool. Use `bind` /
 * `allocate_set` with `compute_pass` to dispatch. Destroy only after GPU work
 * that uses this pipeline has finished.
 *
 * @see factory::make_compute_pipeline, layout_desc, compute_pass, handles::compute_pipeline
 */
namespace owned {

  class compute_pipeline
  {
  public:
    //! Adopts an owned pipeline resource bag.
    [[nodiscard]] static auto make(context &ctx, std::unique_ptr<handles::compute_pipeline> resources)
      -> compute_pipeline
    { return compute_pipeline{ &ctx, std::move(resources) }; }

    compute_pipeline(compute_pipeline const &) = delete;
    auto operator=(compute_pipeline const &) -> compute_pipeline & = delete;

    compute_pipeline(compute_pipeline &&other) noexcept
      : ctx_(std::exchange(other.ctx_, nullptr)), resources_(std::move(other.resources_))
    {}

    auto operator=(compute_pipeline &&other) noexcept -> compute_pipeline &
    {
      if (this != &other) {
        reset();
        ctx_ = std::exchange(other.ctx_, nullptr);
        resources_ = std::move(other.resources_);
      }
      return *this;
    }

    ~compute_pipeline() { reset(); }

    //! Mutable owned Vulkan resources for this pipeline.
    [[nodiscard]] auto resources() noexcept -> handles::compute_pipeline & { return *resources_; }
    //! Const owned Vulkan resources for this pipeline.
    [[nodiscard]] auto resources() const noexcept -> handles::compute_pipeline const & { return *resources_; }

    //! Builds a `compute_bind` for recording with optional descriptor set.
    [[nodiscard]] auto bind(VkDescriptorSet set = VK_NULL_HANDLE) const -> compute_bind
    { return bind_compute(*resources_, set); }

    //! Retains descriptor resource metadata for automatic compute-pass synchronization.
    //! The table must describe the resources currently written into `set`.
    [[nodiscard]] auto bind(VkDescriptorSet set, resource_table const &table) const -> compute_bind
    { return bind_compute(*resources_, set, table); }

    //! Returns the specialized local workgroup size as a `dispatch`.
    [[nodiscard]] auto local_size() const noexcept -> dispatch { return vkexec::local_size(*resources_); }

    //! Returns workgroup counts covering `work_count` invocations along X.
    [[nodiscard]] auto groups_for(std::uint32_t work_count) const noexcept -> dispatch
    { return vkexec::groups_for(*resources_, work_count); }

    //! Sender that allocates an empty descriptor set from this pipeline's pool.
    [[nodiscard]] auto allocate_set_sender() const
    { return ::vkexec::detail::defer_result(detail::allocate_set_factory{ .pipe_ = this }); }
    //! Sender that writes `buffers` into `set`.
    [[nodiscard]] auto update_set_sender(VkDescriptorSet set, std::span<storage_binding const> buffers) const
    {
      return ::vkexec::detail::defer_result(detail::update_set_factory{
        .pipe_ = this, .set_ = set, .buffers_ = std::vector<storage_binding>(buffers.begin(), buffers.end()) });
    }
    //! Sender that writes a generic resource table into `set`.
    [[nodiscard]] auto update_set_sender(VkDescriptorSet set, resource_table resources) const
    {
      return ::vkexec::detail::defer_result(
        detail::update_resources_factory{ .pipe_ = this, .set_ = set, .resources_ = std::move(resources) });
    }

    //! Allocates an empty descriptor set from this pipeline's pool.
    [[nodiscard]] auto allocate_set() const -> result<VkDescriptorSet>;
    //! Writes `buffers` into `set` on the context device.
    [[nodiscard]] auto update_set(VkDescriptorSet set, std::span<storage_binding const> buffers) const -> status;
    //! Writes sampled images, storage images, samplers, or buffers into `set`.
    [[nodiscard]] auto update_set(VkDescriptorSet set, resource_table const &resources) const -> status;

  private:
    friend struct detail::bind_resources_factory;

    compute_pipeline(context *ctx, std::unique_ptr<handles::compute_pipeline> resources) noexcept
      : ctx_(ctx), resources_(std::move(resources))
    {}

    auto reset() noexcept -> void;

    context *ctx_{ nullptr };
    std::unique_ptr<handles::compute_pipeline> resources_;
  };

}// namespace owned

/**
 * Non-owning pair of a `compute_pipeline` and a bound descriptor set for dispatch.
 *
 * `pipe` must outlive use of this binding.
 *
 * @see bind_storage_sender
 */
struct bound_compute_pipeline
{
  owned::compute_pipeline const *pipe_{ nullptr };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  resource_table resources_;

  //! Retains the table's resource uses in the resulting compute binding.
  //! Images need an underlying VkImage and subresource range for graph tracking.
  [[nodiscard]] auto bind() const -> compute_bind { return bind_compute(pipe_->resources(), set_, resources_); }
};

/**
 * Allocates/updates a descriptor set for `buffers` and completes with `bound_compute_pipeline`.
 *
 * @param pipe Pipeline whose layout matches `buffers`.
 * @param buffers Storage bindings to write into the set.
 */
[[nodiscard]] inline auto bind_storage_sender(owned::compute_pipeline const &pipe,
  std::span<storage_binding const> buffers)
{
  return ::vkexec::detail::defer_result(detail::bind_storage_factory{
    .pipe_ = &pipe, .buffers_ = std::vector<storage_binding>(buffers.begin(), buffers.end()) });
}

//! Allocates and writes a descriptor set for generic compute resources.
[[nodiscard]] inline auto bind_resources_sender(owned::compute_pipeline const &pipe, resource_table resources)
{
  return ::vkexec::detail::defer_result(
    detail::bind_resources_factory{ .pipe_ = &pipe, .resources_ = std::move(resources) });
}

//! Uploads push constants using `pipe.resources().pipeline_layout_`.
template<typename T>
auto upload_push_constants(VkCommandBuffer cmd, owned::compute_pipeline const &pipe, T const &params) -> void
{ upload_push_constants(cmd, pipe.resources().pipeline_layout_, params); }

}// namespace vkexec

#endif// VKEXEC_COMPUTE_PIPELINE_HPP
