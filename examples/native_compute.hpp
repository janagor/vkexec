#ifndef VKEXEC_EXAMPLES_NATIVE_COMPUTE_HPP
#define VKEXEC_EXAMPLES_NATIVE_COMPUTE_HPP

#include "native_descriptors.hpp"

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <memory>
#include <span>

namespace vkexec::examples {

// Example-owned pipeline and descriptor storage. GPU work must retire before destruction.
class native_compute
{
  struct objects
  {
    explicit objects(VkDevice device) noexcept : sets_(device) {}
    objects(objects const &) = delete;
    auto operator=(objects const &) -> objects & = delete;
    objects(objects &&) = delete;
    auto operator=(objects &&) -> objects & = delete;
    ~objects()
    {
      vkDestroyPipeline(sets_.device_, pipeline_, nullptr);
      vkDestroyShaderModule(sets_.device_, shader_, nullptr);
      vkDestroyPipelineLayout(sets_.device_, layout_, nullptr);
    }

    descriptor_sets sets_;
    VkPipelineLayout layout_{ VK_NULL_HANDLE };
    VkShaderModule shader_{ VK_NULL_HANDLE };
    VkPipeline pipeline_{ VK_NULL_HANDLE };
  };
  std::unique_ptr<objects> objects_;

public:
  native_compute(VkDevice device,
    std::span<std::uint32_t const> spirv,
    std::span<VkDescriptorType const> types,
    std::uint32_t push_size,
    std::uint32_t max_sets = 1)
    : objects_(std::make_unique<objects>(device))
  {
    objects_->sets_.initialize(types, VK_SHADER_STAGE_COMPUTE_BIT, max_sets);
    VkPushConstantRange const push{ .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = push_size };
    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = types.empty() ? 0U : 1U;
    layout.pSetLayouts = &objects_->sets_.layout_;
    layout.pushConstantRangeCount = push_size == 0 ? 0U : 1U;
    layout.pPushConstantRanges = &push;
    check_vk_result(vkCreatePipelineLayout(device, &layout, nullptr, &objects_->layout_), "vkCreatePipelineLayout");

    VkShaderModuleCreateInfo shader{};
    shader.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader.codeSize = spirv.size_bytes();
    shader.pCode = spirv.data();
    check_vk_result(vkCreateShaderModule(device, &shader, nullptr, &objects_->shader_), "vkCreateShaderModule");

    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkComputePipelineCreateInfo pipeline{};
    pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline.stage.module = objects_->shader_;
    pipeline.stage.pName = "main";
    pipeline.layout = objects_->layout_;
    pipeline.basePipelineIndex = -1;
    check_vk_result(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &objects_->pipeline_),
      "vkCreateComputePipelines");
  }

  [[nodiscard]] auto handle() const noexcept -> VkPipeline { return objects_->pipeline_; }
  [[nodiscard]] auto layout() const noexcept -> VkPipelineLayout { return objects_->layout_; }
  [[nodiscard]] auto allocate(std::span<descriptor_binding const> bindings) const -> VkDescriptorSet
  { return objects_->sets_.allocate(bindings); }
  auto free(VkDescriptorSet set) const -> void
  {
    check_vk_result(
      vkFreeDescriptorSets(objects_->sets_.device_, objects_->sets_.pool_, 1, &set), "vkFreeDescriptorSets");
  }

  auto bind(VkCommandBuffer cmd, VkDescriptorSet set) const -> void
  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, handle());
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout(), 0, 1, &set, 0, nullptr);
  }
};

// Host reads of mapped results follow the GPU readback dependency and completion.
inline auto compute_visible_to_host(VkCommandBuffer cmd) -> void
{
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(
    cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_NATIVE_COMPUTE_HPP
