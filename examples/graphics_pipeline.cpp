#include "graphics_pipeline.hpp"

#include "load_gltf_mesh.hpp"
#include "sync_wait_helpers.hpp"

#include <vkexec/error_helpers.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace vkexec::examples {
namespace {

  auto check_vk(VkResult result, char const *operation) -> void
  {
    if (result != VK_SUCCESS) { abort_with_error(make_vk_error(result, operation)); }
  }

  auto descriptor_type(resource_kind kind) -> VkDescriptorType
  {
    switch (kind) {
    case resource_kind::storage_buffer:
      return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case resource_kind::storage_image:
      return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case resource_kind::sampled_image:
      return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case resource_kind::sampler:
      return VK_DESCRIPTOR_TYPE_SAMPLER;
    }
    fail_check("invalid graphics resource kind");
  }

  struct shader_module
  {
    VkDevice device_;
    VkShaderModule module_{ VK_NULL_HANDLE };

    shader_module(VkDevice device, std::span<std::uint32_t const> spirv) : device_(device)
    {
      VkShaderModuleCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      info.codeSize = spirv.size_bytes();
      info.pCode = spirv.data();
      check_vk(vkCreateShaderModule(device_, &info, nullptr, &module_), "vkCreateShaderModule");
    }
    ~shader_module() { vkDestroyShaderModule(device_, module_, nullptr); }
    shader_module(shader_module const &) = delete;
    auto operator=(shader_module const &) -> shader_module & = delete;
    shader_module(shader_module &&) = delete;
    auto operator=(shader_module &&) -> shader_module & = delete;
  };

  auto build_graphics_pipeline(VkDevice device,
    VkRenderPass render_pass,
    pipeline_settings const &cfg,
    VkPipelineLayout layout,
    VkShaderModule vert_module,
    VkShaderModule frag_module) -> VkPipeline
  {
    static constexpr std::size_t graphics_stage_count = 2;
    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    std::array<VkPipelineShaderStageCreateInfo, graphics_stage_count> stages{};
    stages.at(0).sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages.at(0).stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages.at(0).module = vert_module;
    stages.at(0).pName = "main";
    stages.at(1).sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages.at(1).stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages.at(1).module = frag_module;
    stages.at(1).pName = "main";

    constexpr std::uint32_t mesh_binding_index = 0;
    constexpr std::uint32_t mesh_position_location = 0;
    constexpr std::uint32_t mesh_color_location = 1;
    constexpr std::uint32_t mesh_normal_location = 2;
    constexpr std::uint32_t mesh_attribute_count = 4;

    VkVertexInputBindingDescription mesh_binding{};
    std::array<VkVertexInputAttributeDescription, mesh_attribute_count> mesh_attributes{};
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    if (cfg.mesh_vertices_) {
      mesh_binding.binding = mesh_binding_index;
      mesh_binding.stride = static_cast<std::uint32_t>(sizeof(mesh_vertex));
      mesh_binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
      mesh_attributes.at(0).location = mesh_position_location;
      mesh_attributes.at(0).binding = mesh_binding_index;
      mesh_attributes.at(0).format = VK_FORMAT_R32G32B32_SFLOAT;
      mesh_attributes.at(0).offset = static_cast<std::uint32_t>(offsetof(mesh_vertex, position_));
      mesh_attributes.at(1).location = mesh_color_location;
      mesh_attributes.at(1).binding = mesh_binding_index;
      mesh_attributes.at(1).format = VK_FORMAT_R32G32B32_SFLOAT;
      mesh_attributes.at(1).offset = static_cast<std::uint32_t>(offsetof(mesh_vertex, color_));
      mesh_attributes.at(2).location = mesh_normal_location;
      mesh_attributes.at(2).binding = mesh_binding_index;
      mesh_attributes.at(2).format = VK_FORMAT_R32G32B32_SFLOAT;
      mesh_attributes.at(2).offset = static_cast<std::uint32_t>(offsetof(mesh_vertex, normal_));
      mesh_attributes.at(3).location = 3;
      mesh_attributes.at(3).binding = mesh_binding_index;
      mesh_attributes.at(3).format = VK_FORMAT_R32G32_SFLOAT;
      mesh_attributes.at(3).offset = static_cast<std::uint32_t>(offsetof(mesh_vertex, texcoord_));
      vertex_input.vertexBindingDescriptionCount = 1;
      vertex_input.pVertexBindingDescriptions = &mesh_binding;
      vertex_input.vertexAttributeDescriptionCount = cfg.mesh_position_only_ ? 1U : mesh_attribute_count;
      vertex_input.pVertexAttributeDescriptions = mesh_attributes.data();
    }

    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = cfg.topology_;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;

    // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth_stencil.depthTestEnable = cfg.depth_test_ ? VK_TRUE : VK_FALSE;
    depth_stencil.depthWriteEnable = cfg.depth_test_ ? VK_TRUE : VK_FALSE;
    depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;
    depth_stencil.depthBoundsTestEnable = VK_FALSE;
    depth_stencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState blend_attachment{};
    blend_attachment.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT)
                                      | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT)
                                      | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT)
                                      | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
    if (cfg.alpha_blend_) {
      blend_attachment.blendEnable = VK_TRUE;
      blend_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      blend_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      blend_attachment.colorBlendOp = VK_BLEND_OP_ADD;
      blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      blend_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      blend_attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    std::vector<VkPipelineColorBlendAttachmentState> color_blends(cfg.color_attachments_, blend_attachment);
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = cfg.color_attachments_;
    blend.pAttachments = color_blends.data();

    std::array dynamic_states{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = static_cast<std::uint32_t>(stages.size());
    gpci.pStages = stages.data();
    gpci.pVertexInputState = &vertex_input;
    gpci.pInputAssemblyState = &input_assembly;
    gpci.pViewportState = &viewport_state;
    gpci.pRasterizationState = &raster;
    gpci.pMultisampleState = &multisample;
    gpci.pDepthStencilState = &depth_stencil;
    gpci.pColorBlendState = &blend;
    gpci.pDynamicState = &dynamic;
    gpci.layout = layout;
    gpci.renderPass = render_pass;
    gpci.subpass = 0;
    VkPipeline pipeline{ VK_NULL_HANDLE };
    check_vk(
      vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline), "vkCreateGraphicsPipelines");
    return pipeline;
  }

}// namespace

struct graphics_pipeline::state
{
  explicit state(VkDevice device) : device_(device) {}
  state(state const &) = delete;
  auto operator=(state const &) -> state & = delete;
  state(state &&) = delete;
  auto operator=(state &&) -> state & = delete;

  VkDevice device_;
  VkDescriptorSetLayout set_layout_{ VK_NULL_HANDLE };
  VkDescriptorPool pool_{ VK_NULL_HANDLE };
  VkDescriptorSet set_{ VK_NULL_HANDLE };
  VkPipelineLayout layout_{ VK_NULL_HANDLE };
  VkPipeline pipeline_{ VK_NULL_HANDLE };

  ~state()
  {
    vkDestroyPipeline(device_, pipeline_, nullptr);
    vkDestroyPipelineLayout(device_, layout_, nullptr);
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
  }

  auto allocate_descriptors(resource_table const &resources) -> void
  {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorPoolSize> sizes;
    for (auto const &binding : resources.entries()) {
      auto const type = descriptor_type(binding.resource_.kind_);
      bindings.push_back({ .binding = binding.slot_,
        .descriptorType = type,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .pImmutableSamplers = nullptr });
      auto found = std::ranges::find(sizes, type, &VkDescriptorPoolSize::type);
      if (found != sizes.end()) {
        ++found->descriptorCount;
      } else {
        sizes.push_back({ .type = type, .descriptorCount = 1 });
      }
    }
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout_info.pBindings = bindings.data();
    check_vk(vkCreateDescriptorSetLayout(device_, &layout_info, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pool_info.pPoolSizes = sizes.data();
    check_vk(vkCreateDescriptorPool(device_, &pool_info, nullptr, &pool_), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &set_layout_;
    check_vk(vkAllocateDescriptorSets(device_, &alloc, &set_), "vkAllocateDescriptorSets");
    write_resource_descriptors(device_, set_, resources.entries());
  }
};

graphics_pipeline::graphics_pipeline(VkDevice device,
  VkRenderPass render_pass,
  pipeline_settings settings,
  std::span<std::uint32_t const> vertex_spirv,
  std::span<std::uint32_t const> fragment_spirv,
  resource_table const &resources)
  : state_(std::make_unique<state>(device))
{
  if (!resources.empty()) { state_->allocate_descriptors(resources); }
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  if (!resources.empty()) {
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &state_->set_layout_;
  }
  check_vk(vkCreatePipelineLayout(device, &layout_info, nullptr, &state_->layout_), "vkCreatePipelineLayout");

  shader_module const vertex{ device, vertex_spirv };
  shader_module const fragment{ device, fragment_spirv };
  state_->pipeline_ =
    build_graphics_pipeline(device, render_pass, settings, state_->layout_, vertex.module_, fragment.module_);
}

graphics_pipeline::~graphics_pipeline() = default;
graphics_pipeline::graphics_pipeline(graphics_pipeline &&) noexcept = default;
auto graphics_pipeline::operator=(graphics_pipeline &&) noexcept -> graphics_pipeline & = default;

auto graphics_pipeline::handle() const noexcept -> VkPipeline { return state_->pipeline_; }
auto graphics_pipeline::layout() const noexcept -> VkPipelineLayout { return state_->layout_; }
auto graphics_pipeline::descriptors() const noexcept -> VkDescriptorSet { return state_->set_; }

auto storage_resources(std::span<storage_binding const> buffers) -> resource_table
{
  std::vector<resource_binding> resources;
  resources.reserve(buffers.size());
  for (auto const &buffer : buffers) {
    resources.push_back({ .slot_ = buffer.binding_, .resource_ = buffer_resource(buffer.buffer_, buffer.byte_size_) });
  }
  return resource_table{ std::move(resources) };
}

auto set_viewport(VkCommandBuffer cmd, VkExtent2D extent) -> void
{
  VkViewport const viewport{ .x = 0.0F,
    .y = 0.0F,
    .width = static_cast<float>(extent.width),
    .height = static_cast<float>(extent.height),
    .minDepth = 0.0F,
    .maxDepth = 1.0F };
  VkRect2D const scissor{ .offset = {}, .extent = extent };
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);
}

auto begin_color_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  VkClearColorValue color) -> void
{
  std::array<VkClearValue, 2> const clears{ VkClearValue{ .color = color },
    VkClearValue{ .depthStencil = { .depth = 1.0F, .stencil = 0 } } };
  VkRenderPassBeginInfo info{};
  info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  info.renderPass = render_pass;
  info.framebuffer = framebuffer;
  info.renderArea.extent = extent;
  info.clearValueCount = static_cast<std::uint32_t>(clears.size());
  info.pClearValues = clears.data();
  vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
}

}// namespace vkexec::examples
