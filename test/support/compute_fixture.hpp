#ifndef VKEXEC_TEST_COMPUTE_FIXTURE_HPP
#define VKEXEC_TEST_COMPUTE_FIXTURE_HPP

#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vkexec::test {

// Native Vulkan storage-buffer descriptor and pipeline ownership for compute tests.
struct compute_fixture
{
  VkDevice device_;
  VkShaderModule shader_{ VK_NULL_HANDLE };
  VkDescriptorSetLayout set_layout_{ VK_NULL_HANDLE };
  VkPipelineLayout layout_{ VK_NULL_HANDLE };
  VkPipeline pipeline_{ VK_NULL_HANDLE };
  VkDescriptorPool pool_{ VK_NULL_HANDLE };
  VkDescriptorSet set_{ VK_NULL_HANDLE };

  explicit compute_fixture(VkDevice device) noexcept : device_(device) {}
  compute_fixture(compute_fixture const &) = delete;
  auto operator=(compute_fixture const &) -> compute_fixture & = delete;
  compute_fixture(compute_fixture &&) = delete;
  auto operator=(compute_fixture &&) -> compute_fixture & = delete;
  ~compute_fixture()
  {
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    vkDestroyPipeline(device_, pipeline_, nullptr);
    vkDestroyPipelineLayout(device_, layout_, nullptr);
    vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    vkDestroyShaderModule(device_, shader_, nullptr);
  }

  [[nodiscard]] static auto make(VkDevice device,
    std::span<std::uint32_t const> spirv,
    std::span<VkDescriptorBufferInfo const> buffers = {},
    std::uint32_t push_size = 0) -> vkexec::detail::result<std::unique_ptr<compute_fixture>>
  {
    auto owner = std::make_unique<compute_fixture>(device);
    if (!buffers.empty()) { VKEXEC_TRY(owner->initialize_descriptors(buffers)); }
    VkPushConstantRange const push{ .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = push_size };
    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = buffers.empty() ? 0U : 1U;
    layout.pSetLayouts = &owner->set_layout_;
    layout.pushConstantRangeCount = push_size == 0 ? 0U : 1U;
    layout.pPushConstantRanges = &push;
    if (auto result = vkCreatePipelineLayout(device, &layout, nullptr, &owner->layout_); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkCreatePipelineLayout");
    }

    VkShaderModuleCreateInfo shader{};
    shader.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader.codeSize = spirv.size_bytes();
    shader.pCode = spirv.data();
    if (auto result = vkCreateShaderModule(device, &shader, nullptr, &owner->shader_); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkCreateShaderModule");
    }

    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkComputePipelineCreateInfo pipeline{};
    pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline.stage.module = owner->shader_;
    pipeline.stage.pName = "main";
    pipeline.layout = owner->layout_;
    pipeline.basePipelineIndex = -1;
    if (auto result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &owner->pipeline_);
      result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkCreateComputePipelines");
    }
    return owner;
  }

private:
  auto initialize_descriptors(std::span<VkDescriptorBufferInfo const> buffers) -> vkexec::detail::status
  {
    auto const count = static_cast<std::uint32_t>(buffers.size());
    std::vector<VkDescriptorSetLayoutBinding> bindings(buffers.size());
    for (std::uint32_t index = 0; index < count; ++index) {
      bindings.at(index) = { .binding = index,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .pImmutableSamplers = nullptr };
    }
    VkDescriptorSetLayoutCreateInfo set_layout{};
    set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout.bindingCount = count;
    set_layout.pBindings = bindings.data();
    if (auto result = vkCreateDescriptorSetLayout(device_, &set_layout, nullptr, &set_layout_); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkCreateDescriptorSetLayout");
    }

    VkDescriptorPoolSize const size{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = count };
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    if (auto result = vkCreateDescriptorPool(device_, &pool, nullptr, &pool_); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkCreateDescriptorPool");
    }

    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &set_layout_;
    if (auto result = vkAllocateDescriptorSets(device_, &alloc, &set_); result != VK_SUCCESS) {
      return vkexec::detail::fail(result, "vkAllocateDescriptorSets");
    }
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (std::uint32_t index = 0; index < count; ++index) {
      auto &write = writes.at(index);
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstSet = set_;
      write.dstBinding = index;
      write.descriptorCount = 1;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write.pBufferInfo = buffers.subspan(index, 1).data();
    }
    vkUpdateDescriptorSets(device_, count, writes.data(), 0, nullptr);
    return {};
  }
};

}// namespace vkexec::test

#endif// VKEXEC_TEST_COMPUTE_FIXTURE_HPP
