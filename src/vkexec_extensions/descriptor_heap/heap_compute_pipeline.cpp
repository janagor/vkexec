#include <vkexec_extensions/descriptor_heap/heap_compute_pipeline.hpp>

#include "detail/strategy.hpp"

#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/compute_create.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>
#include <vkexec_extensions/descriptor_heap/strategy.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace vkexec {
auto create([[maybe_unused]] descriptor_heap_t strategy,
  context &ctx,
  std::span<std::uint32_t const> spirv,
  heap_layout_desc const &desc) -> result<handles::compute_pipeline>
{
  detail::compute_create_info const info{ .bindings_ = {},
    .push_bytes_ = 0,
    .specialization_ = desc.specialization_,
    .local_size_ = desc.local_size_,
    .create_binding_objects_ = false };
  VKEXEC_TRY_ASSIGN(resources,
    detail::create_compute_resources_with<detail::heap_descriptor_backend>(
      ctx, spirv, info, "create requires non-empty SPIR-V"));
  resources.opaque_descriptors_ = true;
  return resources;
}

auto detail::create_heap_compute_pipeline_spirv_factory::operator()() const -> result<owned::compute_pipeline>
{
  VKEXEC_TRY_ASSIGN(owned, create(strategy_, *ctx_, spirv_, desc_));
  return owned::compute_pipeline::make(*ctx_, std::make_unique<handles::compute_pipeline>(owned));
}

}// namespace vkexec
