#include "example_error.hpp"
#include "native_device.hpp"
#include "native_memory.hpp"

#include <vkexec/detail/config.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>

namespace {
constexpr std::uint32_t local_size_x = 64;
constexpr std::uint32_t group_count = 160;
constexpr std::size_t element_count = static_cast<std::size_t>(group_count) * local_size_x;
constexpr std::uint32_t buffer_count = 2;
constexpr float initial_velocity = 1.5F;
constexpr float timestep = 0.016F;
constexpr float damping = 0.99F;
constexpr float epsilon = 1.0E-4F;

#include "shaders/compute_execution/sim_spirv.hpp"

struct sim_params
{
  float dt_;
  float damping_;
};

auto check_vk(VkResult result, char const *call) -> void
{
  if (result == VK_SUCCESS) { return; }
#if VKEXEC_HAS_EXCEPTIONS
  vkexec::examples::throw_example_error({ .code_ = vkexec::make_vk_error_code(result), .detail_ = call });
#else
  vkexec::examples::abort_with_error({ .code_ = vkexec::make_vk_error_code(result), .detail_ = call });
#endif
}

// Example-owned Vulkan objects for the simulation shader.
struct simulation_pipeline
{
  VkDevice device_;
  VkDescriptorSetLayout set_layout_{ VK_NULL_HANDLE };
  VkPipelineLayout layout_{ VK_NULL_HANDLE };
  VkShaderModule shader_{ VK_NULL_HANDLE };
  VkPipeline pipeline_{ VK_NULL_HANDLE };
  VkDescriptorPool pool_{ VK_NULL_HANDLE };
  VkDescriptorSet set_{ VK_NULL_HANDLE };

  explicit simulation_pipeline(VkDevice device) noexcept : device_(device) {}
  simulation_pipeline(simulation_pipeline const &) = delete;
  auto operator=(simulation_pipeline const &) -> simulation_pipeline & = delete;
  simulation_pipeline(simulation_pipeline &&) = delete;
  auto operator=(simulation_pipeline &&) -> simulation_pipeline & = delete;

  ~simulation_pipeline()
  {
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    vkDestroyPipeline(device_, pipeline_, nullptr);
    vkDestroyShaderModule(device_, shader_, nullptr);
    vkDestroyPipelineLayout(device_, layout_, nullptr);
    vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
  }

  auto initialize(std::array<VkDescriptorBufferInfo, buffer_count> const &buffers) -> void
  {
    std::array<VkDescriptorSetLayoutBinding, buffer_count> bindings{};
    for (std::uint32_t index{}; index < buffer_count; ++index) {
      bindings.at(index) = { .binding = index,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .pImmutableSamplers = nullptr };
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = buffer_count;
    set_layout_info.pBindings = bindings.data();
    check_vk(
      vkCreateDescriptorSetLayout(device_, &set_layout_info, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");

    VkPushConstantRange const push{
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(sim_params)
    };
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    check_vk(vkCreatePipelineLayout(device_, &layout_info, nullptr, &layout_), "vkCreatePipelineLayout");

    VkShaderModuleCreateInfo shader_info{};
    shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_info.codeSize = sim_spirv.size() * sizeof(sim_spirv.front());
    shader_info.pCode = sim_spirv.data();
    check_vk(vkCreateShaderModule(device_, &shader_info, nullptr, &shader_), "vkCreateShaderModule");
    VkComputePipelineCreateInfo const pipeline_info{ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = shader_,
        .pName = "main",
        .pSpecializationInfo = nullptr },
      .layout = layout_,
      .basePipelineHandle = VK_NULL_HANDLE,
      .basePipelineIndex = -1 };
    check_vk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline_),
      "vkCreateComputePipelines");

    VkDescriptorPoolSize const pool_size{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = buffer_count };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    check_vk(vkCreateDescriptorPool(device_, &pool_info, nullptr, &pool_), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    check_vk(vkAllocateDescriptorSets(device_, &alloc_info, &set_), "vkAllocateDescriptorSets");

    std::array<VkWriteDescriptorSet, buffer_count> writes{};
    for (std::uint32_t index{}; index < buffer_count; ++index) {
      auto &write = writes.at(index);
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstSet = set_;
      write.dstBinding = index;
      write.descriptorCount = 1;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write.pBufferInfo = &buffers.at(index);
    }
    vkUpdateDescriptorSets(device_, buffer_count, writes.data(), 0, nullptr);
  }
};
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto device = vkexec::examples::require_value(vkexec::examples::native_device::make({ .validation_layers_ = true }));
  auto const queue = device.queue();
  vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
  // The mapped buffers are owned by the example and kept alive through completion.
  auto positions = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, 0.0F));
  auto velocities = vkexec::examples::require_value(
    vkexec::examples::make_storage_buffer(device.physical_device(), device.device(), element_count, initial_velocity));

  simulation_pipeline resources{ ctx.device() };
  resources.initialize(
    { VkDescriptorBufferInfo{ .buffer = positions.handle(), .offset = 0, .range = positions.byte_size() },
      VkDescriptorBufferInfo{ .buffer = velocities.handle(), .offset = 0, .range = velocities.byte_size() } });

  sim_params const params{ .dt_ = timestep, .damping_ = damping };

  auto work =
    stdexec::schedule(ctx.get_scheduler())
    | vkexec::record([pipeline = resources.pipeline_, layout = resources.layout_, set = resources.set_, params](
                       VkCommandBuffer cmd) -> void {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        vkCmdDispatch(cmd, group_count, 1, 1);
      })
    | vkexec::record([](VkCommandBuffer cmd) -> void {
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_HOST_BIT,
          0,
          1,
          &barrier,
          0,
          nullptr,
          0,
          nullptr);
      });
  auto const completed = stdexec::sync_wait(work);
  if (!completed) { vkexec::examples::fail_check("Vulkan execution stopped"); }
  if (auto result = positions.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }
  if (auto result = velocities.invalidate(); !result) { vkexec::examples::abort_with_error(result.error()); }

  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
  float const expected_v = initial_velocity * damping;
  float const expected_p = expected_v * timestep;
  // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  for (std::size_t const index : { std::size_t{ 0 }, element_count / 2, element_count - 1 }) {
    if (std::fabs(velocities.float_values()[index] - expected_v) > epsilon
        || std::fabs(positions.float_values()[index] - expected_p) > epsilon) {
      std::cerr << "mismatch at " << index << ": p=" << positions.float_values()[index]
                << " v=" << velocities.float_values()[index] << " (expected p=" << expected_p << " v=" << expected_v
                << ")\n";
      vkexec::examples::fail_check("sim result mismatch");
    }
  }

  std::cout << "vkexec execution sim ok: p[0]=" << positions.float_values()[0]
            << " v[0]=" << velocities.float_values()[0] << '\n';
  // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

  // NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
