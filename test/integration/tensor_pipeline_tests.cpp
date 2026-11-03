// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>
#include <vkexec/tensor.hpp>
#include <vkexec/tensor_pass.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/feature.hpp>

#include <stdexec/execution.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

namespace {

constexpr std::size_t count = 8;
constexpr float fill = 1.5F;
constexpr std::uint32_t local_size = 8;

constexpr std::string_view scale_glsl = R"(
#version 450
layout(local_size_x = 8) in;
layout(set = 0, binding = 0) buffer Values { float data[]; } values;
layout(push_constant) uniform Push { float scale; } pc;
void main() {
  values.data[gl_GlobalInvocationID.x] *= pc.scale;
}
)";

struct scale_params
{
  float scale_;
};

[[nodiscard]] auto require_tensor_context() -> std::unique_ptr<vkexec::context>
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 2;
  vkexec::feat::configure<vkexec::feat::buffer_device_address>(requirements);
  return vkexec::test::sync_wait_value(vkexec::factory::make_context({ .requirements_ = std::move(requirements) }));
}

}// namespace

TEST_CASE("tensor_pass uploads, dispatches, and downloads tensors", "[vkexec][tensor][gpu]")
{
  auto ctx = require_tensor_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto values = vkexec::test::sync_wait_value(vkexec::factory::make_tensor(allocator, count, fill));

  auto resources_result = vkexec::create(*ctx,
    scale_glsl,
    vkexec::layout_desc{
      .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = { vkexec::buffer_access::readwrite },
      .push_constant_size_ = sizeof(scale_params),
      .specialization_ = {},
      .local_size_ = { local_size, 1, 1 },
    },
    "tensor_pass.comp");
  REQUIRE(resources_result);
  auto pipeline = vkexec::owned::compute_pipeline::make(
    *ctx, std::make_unique<vkexec::handles::compute_pipeline>(vkexec::expected_take(resources_result)));
  auto &resources = pipeline.resources();

  std::array const bindings{ values.storage_binding(0) };
  auto bound_result = vkexec::bind_storage(*ctx, resources, bindings);
  REQUIRE(bound_result);
  auto bound = vkexec::expected_take(bound_result);

  scale_params const params{ .scale_ = 2.0F };
  auto const bind =
    vkexec::bind_compute(resources, bound.set_)
      .with_resources({}, { vkexec::read_write(values.vk_buffer(), vkexec::buffer_usage::storage_compute) });
  auto completed = vkexec::test::sync_wait_sender(
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::tensor_pass(bind, params, vkexec::groups_for(resources, static_cast<std::uint32_t>(count)), values));
  REQUIRE(vkexec::test::sync_wait_completed(completed));
  REQUIRE(values.span().front() == fill * params.scale_);
  REQUIRE(values.span().back() == fill * params.scale_);

  vkexec::free_compute_set(*ctx, resources, bound.set_);
}

// NOLINTEND(readability-function-cognitive-complexity)
