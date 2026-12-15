// Verify that public factory headers compose after the typed buffer helper.
// clang-format off
#include <vkexec/buffer.hpp> // IWYU pragma: keep
#include <vkexec_vma/allocator.hpp>
// clang-format on

#include <vkexec/context.hpp>

namespace {
[[maybe_unused]] auto compile_public_factories(vkexec::context &ctx) -> void
{ [[maybe_unused]] auto allocator = vkexec::vma::factory::make_allocator(ctx); }
}// namespace
