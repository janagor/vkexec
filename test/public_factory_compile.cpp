// Verify that public factory headers compose after the typed buffer helper.
// clang-format off
#include <vkexec/buffer.hpp> // IWYU pragma: keep
#include <vkexec/compute_pipeline.hpp>
#include <vkexec_vma/allocator.hpp>
// clang-format on

#include <cstdint>
#include <span>
#include <string_view>
#include <vkexec/context.hpp>
#include <vkexec/pipeline.hpp>

namespace {
[[maybe_unused]] auto compile_public_factories(vkexec::context &ctx,
  std::span<std::uint32_t const> spirv,
  vkexec::layout_desc const &layout) -> void
{
  [[maybe_unused]] auto spv = vkexec::factory::make_compute_pipeline(ctx, spirv, layout);
  [[maybe_unused]] auto allocator = vkexec::vma::factory::make_allocator(ctx);
}
}// namespace
