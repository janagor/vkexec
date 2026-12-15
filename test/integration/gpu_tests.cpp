#include "compute_fixture.hpp"
#include "native_barriers.hpp"
#include "test_helpers.hpp"
#include "vma_test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/buffer.hpp>
#include <vkexec/context.hpp>
#include <vkexec/pass.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace {
constexpr std::uint32_t local_size = 64;
constexpr float epsilon = 1.0E-4F;

#include "shaders/gpu_tests/add_spirv.hpp"
#include "shaders/gpu_tests/scale_spirv.hpp"
#include "shaders/gpu_tests/sim_spirv.hpp"

struct sim_params
{
  float dt_;
  float damping_;
};

struct pass_params
{
  float value_;
};
}// namespace

TEST_CASE("native compute updates caller-owned descriptor buffers", "[vkexec][gpu][execution]")
{
  constexpr std::size_t count = 128;
  constexpr float initial_velocity = 1.5F;
  constexpr float timestep = 0.016F;
  constexpr float damping = 0.99F;
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto positions = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, 0.0F));
  auto velocities = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial_velocity));
  std::array const descriptors{ VkDescriptorBufferInfo{
                                  .buffer = positions.handle(), .offset = 0, .range = positions.byte_size() },
    VkDescriptorBufferInfo{ .buffer = velocities.handle(), .offset = 0, .range = velocities.byte_size() } };
  auto compute = vkexec::test::compute_fixture::make(ctx->device(), sim_spirv, descriptors, sizeof(sim_params));
  REQUIRE(compute);
  auto const &pipeline = **compute;

  auto graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([&pipeline](VkCommandBuffer cmd) -> void {
    sim_params const params{ .dt_ = timestep, .damping_ = damping };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout_, 0, 1, &pipeline.set_, 0, nullptr);
    vkCmdPushConstants(cmd, pipeline.layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    vkCmdDispatch(cmd, count / local_size, 1, 1);
  })
               | vkexec::test::record_host_visibility(
                 positions.handle(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT)
               | vkexec::test::record_host_visibility(
                 velocities.handle(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  REQUIRE(stdexec::sync_wait(graph));
  REQUIRE(positions.resource().invalidate());
  REQUIRE(velocities.resource().invalidate());

  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  for (auto value : std::span{ positions.data(), positions.size() }) {
    CHECK(std::fabs(value - expected_p) <= epsilon);
  }
  for (auto value : std::span{ velocities.data(), velocities.size() }) {
    CHECK(std::fabs(value - expected_v) <= epsilon);
  }
}

TEST_CASE("native producer and consumer share a recording with explicit synchronization", "[vkexec][gpu][execution]")
{
  constexpr std::size_t count = 64;
  constexpr float initial = 1.0F;
  constexpr float add = 3.0F;
  constexpr float scale = 2.0F;
  auto ctx = vkexec::test::require_context();
  auto allocator = vkexec::test::require_allocator(*ctx);
  auto values = vkexec::test::sync_wait_value(vkexec::factory::make_buffer(allocator, count, initial));
  VkDescriptorBufferInfo const descriptor{ .buffer = values.handle(), .offset = 0, .range = values.byte_size() };
  std::span const descriptors{ &descriptor, 1 };
  auto producer = vkexec::test::compute_fixture::make(ctx->device(), add_spirv, descriptors, sizeof(pass_params));
  auto consumer = vkexec::test::compute_fixture::make(ctx->device(), scale_spirv, descriptors, sizeof(pass_params));
  REQUIRE(producer);
  REQUIRE(consumer);

  // The two native layouts are compatible, so the caller may reuse the producer's set.
  VkCommandBuffer producer_cmd{ VK_NULL_HANDLE };
  VkCommandBuffer consumer_cmd{ VK_NULL_HANDLE };
  auto dispatch = [set = (*producer)->set_](vkexec::test::compute_fixture const &pipeline,
                    pass_params params,
                    VkCommandBuffer &observed) -> auto {
    return vkexec::record([&pipeline, params, &observed, set](VkCommandBuffer cmd) -> void {
      observed = cmd;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout_, 0, 1, &set, 0, nullptr);
      vkCmdPushConstants(cmd, pipeline.layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
      vkCmdDispatch(cmd, count / local_size, 1, 1);
    });
  };
  auto graph = stdexec::schedule(ctx->get_scheduler())
               | dispatch(**producer, pass_params{ .value_ = add }, producer_cmd)
               | vkexec::record([](VkCommandBuffer cmd) -> void {
                   VkMemoryBarrier dependency{};
                   dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                   dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                   dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                   vkCmdPipelineBarrier(cmd,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     0,
                     1,
                     &dependency,
                     0,
                     nullptr,
                     0,
                     nullptr);
                 })
               | dispatch(**consumer, pass_params{ .value_ = scale }, consumer_cmd)
               | vkexec::test::record_host_visibility(
                 values.handle(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  REQUIRE(stdexec::sync_wait(graph));
  REQUIRE(producer_cmd != VK_NULL_HANDLE);
  CHECK(producer_cmd == consumer_cmd);
  REQUIRE(values.resource().invalidate());

  constexpr float expected = (initial + add) * scale;
  for (auto value : std::span{ values.data(), values.size() }) { CHECK(std::fabs(value - expected) <= epsilon); }
}
