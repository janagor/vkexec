// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/barrier.hpp>
#include <vkexec/bind_resources.hpp>
#include <vkexec/buffer.hpp>
#include <vkexec/compute_pipeline.hpp>
#include <vkexec/context.hpp>
#include <vkexec/descriptor_schema.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/error.hpp>
#include <vkexec/image_view.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_allocator.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sampler.hpp>
#include <vkexec/schema_pass.hpp>
#include <vkexec_vma/image.hpp>

#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

namespace {

constexpr std::uint32_t local_size = 64;

constexpr std::string_view sim_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Positions { float data[]; } positions;
layout(set = 0, binding = 1) buffer Velocities { float data[]; } velocities;
layout(push_constant) uniform Push { float dt; float damping; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  float v = velocities.data[i] * pc.damping;
  float p = positions.data[i] + v * pc.dt;
  velocities.data[i] = v;
  positions.data[i] = p;
}
)";

constexpr std::string_view add_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Values { float data[]; } values;
layout(push_constant) uniform Push { float value; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  values.data[i] = values.data[i] + pc.value;
}
)";

constexpr std::string_view scale_glsl = R"(
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Values { float data[]; } values;
layout(push_constant) uniform Push { float value; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  values.data[i] = values.data[i] * pc.value;
}
)";

struct sim_params
{
  float dt_;
  float damping_;
};

struct pass_params
{
  float value_;
};

using sim_schema = vkexec::descriptor_schema<vkexec::storage_buffer<0>, vkexec::storage_buffer<1>>;
using image_schema =
  vkexec::descriptor_schema<vkexec::storage_image<0>, vkexec::sampled_image<1>, vkexec::sampler_binding<2>>;

auto make_one_buffer_layout() -> vkexec::layout_desc
{
  return vkexec::layout_desc{
    .binding_kinds_ = {},
    .binding_slots_ = {},
    .bindings_ = { vkexec::buffer_access::readwrite },
    .push_constant_size_ = sizeof(pass_params),
    .specialization_ = {},
    .local_size_ = { local_size, 1, 1 },
  };
}

auto make_sim_layout() -> vkexec::layout_desc
{
  return vkexec::layout_desc{
    .binding_kinds_ = {},
    .binding_slots_ = {},
    .bindings_ = { vkexec::buffer_access::readwrite, vkexec::buffer_access::readwrite },
    .push_constant_size_ = sizeof(sim_params),
    .specialization_ = {},
    .local_size_ = { local_size, 1, 1 },
  };
}

}// namespace

TEST_CASE("compute pipeline rejects zero local size dimensions", "[vkexec][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::array<std::uint32_t, 1> const spirv{ 0U };

  for (std::size_t dimension = 0; dimension < 3; ++dimension) {
    vkexec::layout_desc desc{};
    desc.local_size_.at(dimension) = 0U;
    auto result = vkexec::create(*ctx, spirv, desc);
    REQUIRE(!result.has_value());
    REQUIRE(result.error().code_ == vkexec::make_error_code(vkexec::errc::invalid_argument));
    REQUIRE(result.error().message() == "compute local size dimensions must be greater than zero");
  }
}

TEST_CASE("headless compute pipeline updates buffers", "[vkexec][gpu]")
{
  constexpr std::size_t count = 128;
  constexpr float initial_velocity = 1.5F;
  constexpr float timestep = 0.016F;
  constexpr float damping = 0.99F;
  constexpr float epsilon = 1.0E-4F;

  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto positions = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, 0.0F));
  auto velocities = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial_velocity));
  auto pipe = vkexec::test::sync_wait_value(
    vkexec::factory::make_compute_pipeline(*ctx, sim_glsl, make_sim_layout(), "sim.comp"));

  auto set_result = pipe.allocate_set();
  REQUIRE(set_result.has_value());
  auto *set = vkexec::expected_take(set_result);
  std::array const bindings{
    vkexec::storage_binding{ .buffer_ = positions.vk_buffer(), .byte_size_ = count * sizeof(float), .binding_ = 0 },
    vkexec::storage_binding{ .buffer_ = velocities.vk_buffer(), .byte_size_ = count * sizeof(float), .binding_ = 1 },
  };
  REQUIRE(pipe.update_set(set, bindings));

  auto const resources =
    vkexec::bindings(vkexec::resource_binding{ .slot_ = 0,
                       .resource_ = vkexec::buffer_resource(positions.vk_buffer(), bindings.front().byte_size_) },
      vkexec::resource_binding{
        .slot_ = 1, .resource_ = vkexec::buffer_resource(velocities.vk_buffer(), bindings.back().byte_size_) });

  sim_params const params{ .dt_ = timestep, .damping_ = damping };
  auto waited = vkexec::test::sync_wait_sender(
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::compute_pass(pipe, set, resources, params, static_cast<std::uint32_t>(count)));
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  REQUIRE(std::fabs(positions.data()[0] - expected_p) <= epsilon);
  REQUIRE(std::fabs(velocities.data()[0] - expected_v) <= epsilon);
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

TEST_CASE("classic compute borrowable path without owning pipeline", "[vkexec][gpu][execution]")
{
  constexpr std::size_t count = 128;
  constexpr float initial_velocity = 1.5F;
  constexpr float timestep = 0.016F;
  constexpr float damping = 0.99F;
  constexpr float epsilon = 1.0E-4F;

  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto positions = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, 0.0F));
  auto velocities = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial_velocity));

  auto resources_result = vkexec::create(*ctx,
    sim_glsl,
    vkexec::layout_desc_from_schema(sim_schema{}, sizeof(sim_params), { local_size, 1, 1 }),
    "sim_execution.comp");
  REQUIRE(resources_result.has_value());
  auto resources = vkexec::expected_take(resources_result);

  sim_params const params{ .dt_ = timestep, .damping_ = damping };
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::schema_pass(sim_schema{}, resources, params, static_cast<std::uint32_t>(count), positions, velocities);
  auto waited = vkexec::test::sync_wait_sender(graph);
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  REQUIRE(std::fabs(positions.data()[0] - expected_p) <= epsilon);
  REQUIRE(std::fabs(velocities.data()[0] - expected_v) <= epsilon);
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  vkexec::destroy(*ctx, resources);
}

TEST_CASE("classic resource_table lowers image and sampler entries", "[vkexec][gpu][resource_table]")
{
  constexpr std::string_view empty_compute_glsl = R"(#version 450
layout(local_size_x = 1) in;
void main() {}
)";

  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto img = vkexec::test::sync_wait_value(vkexec::allocate_image(allocator,
    vkexec::image_create_info{ .extent_ = { .width = 1, .height = 1, .depth = 1 },
      .format_ = VK_FORMAT_R16G16B16A16_SFLOAT,
      .usage_ = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT)
                | static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT),
      .queue_families_ = {} }));
  auto view = vkexec::test::sync_wait_value(vkexec::vma::factory::make_image_view(*ctx, img));
  auto image_sampler = vkexec::test::sync_wait_value(vkexec::factory::make_sampler(*ctx));
  auto resources_result =
    vkexec::create(*ctx, empty_compute_glsl, vkexec::layout_desc_from_schema(image_schema{}), "table_images.comp");
  REQUIRE(resources_result.has_value());
  auto resources = vkexec::expected_take(resources_result);
  auto const table = vkexec::make_resource_table(image_schema{},
    vkexec::storage_image_resource(view.handle()),
    vkexec::sampled_image_resource(view.handle(), VK_IMAGE_LAYOUT_GENERAL),
    vkexec::sampler_resource(image_sampler.handle()));

  auto graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::bind_resources(resources, table)
               | vkexec::compute_pass(vkexec::bind_compute(resources).with_resources({}, {}), vkexec::dispatch{});
  auto waited = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  vkexec::destroy(*ctx, resources);
}

TEST_CASE("chained compute passes reuse descriptor sets safely", "[vkexec][gpu]")
{
  constexpr std::size_t count = 64;
  constexpr float initial = 1.0F;
  constexpr float add = 3.0F;
  constexpr float scale = 2.0F;
  constexpr float epsilon = 1.0E-4F;

  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto values = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial));
  auto add_pipe = vkexec::test::sync_wait_value(
    vkexec::factory::make_compute_pipeline(*ctx, add_glsl, make_one_buffer_layout(), "add.comp"));
  auto scale_pipe = vkexec::test::sync_wait_value(
    vkexec::factory::make_compute_pipeline(*ctx, scale_glsl, make_one_buffer_layout(), "scale.comp"));

  auto set_result = add_pipe.allocate_set();
  REQUIRE(set_result.has_value());
  auto *set = vkexec::expected_take(set_result);
  vkexec::storage_binding const binding{
    .buffer_ = values.vk_buffer(),
    .byte_size_ = count * sizeof(float),
    .binding_ = 0,
  };
  REQUIRE(add_pipe.update_set(set, std::span{ &binding, 1 }));
  REQUIRE(scale_pipe.update_set(set, std::span{ &binding, 1 }));

  auto const access =
    vkexec::read_write(binding.buffer_, VkDeviceSize{}, binding.byte_size_, vkexec::buffer_usage::storage_compute);

  auto graph = stdexec::schedule(ctx->get_scheduler())
               | vkexec::compute_pass(
                 add_pipe, set, {}, { access }, pass_params{ .value_ = add }, static_cast<std::uint32_t>(count))
               | vkexec::compute_pass(
                 scale_pipe, set, {}, { access }, pass_params{ .value_ = scale }, static_cast<std::uint32_t>(count));
  auto waited = vkexec::test::sync_wait_sender(graph);
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  float const expected = (initial + add) * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < count; ++index) {
    REQUIRE(std::fabs(values.data()[index] - expected) <= epsilon);
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

TEST_CASE("chained compute_pass graph completes asynchronously", "[vkexec][gpu]")
{
  constexpr std::size_t count = 64;
  constexpr float initial = 1.0F;
  constexpr float add = 3.0F;
  constexpr float scale = 2.0F;
  constexpr float epsilon = 1.0E-4F;

  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto values = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial));
  auto add_pipe = vkexec::test::sync_wait_value(
    vkexec::factory::make_compute_pipeline(*ctx, add_glsl, make_one_buffer_layout(), "add.comp"));
  auto scale_pipe = vkexec::test::sync_wait_value(
    vkexec::factory::make_compute_pipeline(*ctx, scale_glsl, make_one_buffer_layout(), "scale.comp"));

  auto set_result = add_pipe.allocate_set();
  REQUIRE(set_result.has_value());
  auto *set = vkexec::expected_take(set_result);
  vkexec::storage_binding const binding{
    .buffer_ = values.vk_buffer(),
    .byte_size_ = count * sizeof(float),
    .binding_ = 0,
  };
  REQUIRE(add_pipe.update_set(set, std::span{ &binding, 1 }));
  REQUIRE(scale_pipe.update_set(set, std::span{ &binding, 1 }));

  auto const resources = vkexec::bindings(vkexec::resource_binding{
    .slot_ = binding.binding_, .resource_ = vkexec::buffer_resource(binding.buffer_, binding.byte_size_) });

  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::compute_pass(add_pipe, set, resources, pass_params{ .value_ = add }, static_cast<std::uint32_t>(count))
    | vkexec::barrier::compute_to_compute()
    | vkexec::compute_pass(
      scale_pipe, set, resources, pass_params{ .value_ = scale }, static_cast<std::uint32_t>(count));
  auto waited = vkexec::test::sync_wait_sender(graph);
  REQUIRE(vkexec::test::sync_wait_completed(waited));

  float const expected = (initial + add) * scale;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t index = 0; index < count; ++index) {
    REQUIRE(std::fabs(values.data()[index] - expected) <= epsilon);
  }
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

TEST_CASE("pass graph completes with set_stopped when stop is already requested", "[vkexec][pass]")
{
  // A direct pass sender verifies its own boundary independently of schedule().
  stdexec::inplace_stop_source source;
  source.request_stop();
  vkexec::pass_graph_sender<> sender{
    .state_ = {},
    .steps_ = {},
    .step_queues_ = {},
    .step_predecessors_ = {},
    .presentation_ = {},
    .current_queue_ = {},
  };

  auto const waited = vkexec::test::sync_wait_sender(
    stdexec::write_env(sender, stdexec::prop{ stdexec::get_stop_token, source.get_token() }));
  REQUIRE(vkexec::test::sync_wait_stopped(waited));
}

// NOLINTEND(readability-function-cognitive-complexity)
