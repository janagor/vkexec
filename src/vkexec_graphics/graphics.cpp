#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/mesh.hpp>

#include <vkexec/context.hpp>
#include <vkexec/detail/descriptor_backend.hpp>
#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/record_with_binding.hpp>
#include <vkexec/detail/shader_module.hpp>
#include <vkexec/detail/viewport.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkexec {
namespace {

  constexpr std::uint32_t graphics_descriptor_sets_per_pool = 64;

  auto build_graphics_pipeline(VkDevice device,
    VkRenderPass render_pass,
    graphics_pipeline_config const &cfg,
    VkPipelineLayout layout,
    VkShaderModule vert_module,
    VkShaderModule frag_module) -> result<VkPipeline>
  {
    VkPipelineCreateFlags2CreateInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
    flags_info.flags = detail::set_descriptor_backend::pipeline_create_flags();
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
    if (cfg.use_mesh_vertices_) {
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
    depth_stencil.depthWriteEnable = (cfg.depth_test_ && cfg.depth_write_) ? VK_TRUE : VK_FALSE;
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

    std::vector<VkPipelineColorBlendAttachmentState> color_blends(cfg.color_attachment_count_, blend_attachment);
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = cfg.color_attachment_count_;
    blend.pAttachments = color_blends.data();

    std::array dynamic_states{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
    dynamic.pDynamicStates = dynamic_states.data();

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = flags_info.flags == 0 ? nullptr : &flags_info;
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
    if (VkResult const created = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline);
      created != VK_SUCCESS) {
      return fail(created, "vkCreateGraphicsPipelines failed");
    }
    return pipeline;
  }

  auto make_graphics_pipeline(context &ctx,
    VkRenderPass render_pass,
    graphics_pipeline_config cfg,
    std::span<std::uint32_t const> vs_spv,
    std::span<std::uint32_t const> fs_spv,
    std::span<storage_binding const> buffers) -> result<::vkexec::owned::graphics_pipeline>
  {
    std::vector<resource_binding> resource_bindings;
    resource_bindings.reserve(buffers.size());
    std::ranges::transform(
      buffers, std::back_inserter(resource_bindings), [](storage_binding const &buffer) -> resource_binding {
        return resource_binding{ .slot_ = buffer.binding_,
          .resource_ = buffer_resource(buffer.buffer_, buffer.byte_size_) };
      });
    resource_table table{ std::move(resource_bindings) };
    VKEXEC_TRY_ASSIGN(owned, create(ctx, render_pass, cfg, vs_spv, fs_spv, table));
    auto bound = bind_graphics_resources(ctx, owned, table);
    if (!bound) {
      destroy(ctx, owned);
      return fail(bound);
    }
    return owned::graphics_pipeline::make(
      ctx, std::make_unique<handles::graphics_pipeline>(owned), bound->set_, std::move(table));
  }

}// namespace

auto destroy(context const &ctx, handles::graphics_pipeline &resources) noexcept -> void
{
  VkDevice device = ctx.device();
  if (resources.pipeline_ != VK_NULL_HANDLE) { vkDestroyPipeline(device, resources.pipeline_, nullptr); }
  if (resources.descriptor_pool_ != VK_NULL_HANDLE) {
    VkDescriptorPool pool = resources.descriptor_pool_;
    auto const lock = detail::descriptor_pool_access::lock(ctx, pool);
    detail::set_descriptor_backend::destroy_binding_objects(device, resources);
  } else {
    detail::set_descriptor_backend::destroy_binding_objects(device, resources);
  }
  resources = {};
}

auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::span<std::uint32_t const> vertex_spirv,
  std::span<std::uint32_t const> fragment_spirv,
  std::uint32_t storage_binding_count) -> result<handles::graphics_pipeline>
{
  std::vector<resource_binding> resource_bindings;
  resource_bindings.reserve(storage_binding_count);
  for (std::uint32_t slot = 0; slot < storage_binding_count; ++slot) {
    resource_bindings.push_back(resource_binding{ .slot_ = slot, .resource_ = buffer_resource(VK_NULL_HANDLE, 0) });
  }
  return create(ctx, render_pass, cfg, vertex_spirv, fragment_spirv, resource_table{ std::move(resource_bindings) });
}

auto create(context &ctx,
  VkRenderPass render_pass,
  graphics_pipeline_config cfg,
  std::span<std::uint32_t const> vertex_spirv,
  std::span<std::uint32_t const> fragment_spirv,
  resource_table const &resources) -> result<handles::graphics_pipeline>
{
  if (vertex_spirv.empty() || fragment_spirv.empty()) {
    return fail(errc::invalid_argument, "create requires non-empty SPIR-V");
  }

  handles::graphics_pipeline owned{};
  owned.cfg_ = cfg;
  owned.binding_count_ = static_cast<std::uint32_t>(resources.size());
  VkDevice device = ctx.device();

  std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
  layout_bindings.reserve(resources.size());
  for (resource_binding const &binding : resources.entries()) {
    owned.binding_slots_.push_back(binding.slot_);
    owned.binding_kinds_.push_back(binding.resource_.kind_);
    VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    switch (binding.resource_.kind_) {
    case resource_kind::storage_buffer:
      descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      break;
    case resource_kind::storage_image:
      descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      break;
    case resource_kind::sampled_image:
      descriptor_type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      break;
    case resource_kind::sampler:
      descriptor_type = VK_DESCRIPTOR_TYPE_SAMPLER;
      break;
    }
    layout_bindings.push_back(VkDescriptorSetLayoutBinding{
      .binding = binding.slot_,
      .descriptorType = descriptor_type,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = nullptr,
    });
  }
  detail::descriptor_layout_info const layout_info{ .bindings_ = layout_bindings,
    .push_stages_ = 0,
    .push_bytes_ = 0,
    .sets_per_pool_ = graphics_descriptor_sets_per_pool,
    .create_set_layout_ = !resources.empty(),
    .create_pool_ = !resources.empty() };
  if (auto created = detail::set_descriptor_backend::create_set_and_pipeline_layout(device, owned, layout_info);
    !created) {
    destroy(ctx, owned);
    return fail(created);
  }
  if (auto created = detail::set_descriptor_backend::create_descriptor_pool(device, owned, layout_info); !created) {
    destroy(ctx, owned);
    return fail(created);
  }
  if (auto registered = detail::descriptor_pool_access::register_owned(ctx, owned.descriptor_pool_); !registered) {
    vkDestroyDescriptorPool(device, owned.descriptor_pool_, nullptr);
    owned.descriptor_pool_ = VK_NULL_HANDLE;
    destroy(ctx, owned);
    return fail(registered);
  }

  auto vert = detail::create_shader_module(device, vertex_spirv);
  if (!vert) {
    destroy(ctx, owned);
    return fail(vert);
  }
  VkShaderModule vert_module = expected_take(vert);
  auto frag = detail::create_shader_module(device, fragment_spirv);
  if (!frag) {
    vkDestroyShaderModule(device, vert_module, nullptr);
    destroy(ctx, owned);
    return fail(frag);
  }
  VkShaderModule frag_module = expected_take(frag);

  auto pipeline = build_graphics_pipeline(device, render_pass, cfg, owned.pipeline_layout_, vert_module, frag_module);
  vkDestroyShaderModule(device, frag_module, nullptr);
  vkDestroyShaderModule(device, vert_module, nullptr);
  if (!pipeline) {
    destroy(ctx, owned);
    return fail(pipeline);
  }
  owned.pipeline_ = expected_take(pipeline);
  return owned;
}

auto allocate_graphics_set(context const &ctx, handles::graphics_pipeline const &pipe) -> result<VkDescriptorSet>
{
  if (pipe.descriptor_pool_ == VK_NULL_HANDLE || pipe.set_layout_ == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "allocate_graphics_set requires a descriptor pool and set layout");
  }
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pipe.descriptor_pool_;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &pipe.set_layout_;
  VkDescriptorSet set{ VK_NULL_HANDLE };
  auto const lock = detail::descriptor_pool_access::lock(ctx, pipe.descriptor_pool_);
  if (VkResult const result = vkAllocateDescriptorSets(ctx.device(), &dsai, &set); result != VK_SUCCESS) {
    return fail(result, "vkAllocateDescriptorSets failed (graphics)");
  }
  return set;
}

auto bind_graphics_storage(context &ctx,
  handles::graphics_pipeline const &pipe,
  std::span<storage_binding const> buffers) -> result<bound_graphics>
{
  if (buffers.size() != pipe.binding_count_) {
    return fail(errc::invalid_argument, "bind_graphics_storage buffer count must match binding_count");
  }
  if (buffers.empty()) { return bound_graphics{ .pipe_ = &pipe, .set_ = VK_NULL_HANDLE }; }
  VKEXEC_TRY_ASSIGN(set, allocate_graphics_set(ctx, pipe));
  write_storage_descriptors(ctx.device(), set, buffers);
  return bound_graphics{ .pipe_ = &pipe, .set_ = set };
}

auto bind_graphics_resources(context &ctx, handles::graphics_pipeline const &pipe, resource_table const &resources)
  -> result<bound_graphics>
{
  if (resources.size() != pipe.binding_count_) {
    return fail(errc::invalid_argument, "graphics resource count must match binding count");
  }
  if (resources.empty()) { return bound_graphics{ .pipe_ = &pipe, .set_ = VK_NULL_HANDLE }; }
  VKEXEC_TRY_ASSIGN(set, allocate_graphics_set(ctx, pipe));
  write_resource_descriptors(ctx.device(), set, resources.entries());
  return bound_graphics{ .pipe_ = &pipe, .set_ = set };
}

auto free_graphics_set(context const &ctx, handles::graphics_pipeline const &pipe, VkDescriptorSet set) noexcept -> void
{
  if (set == VK_NULL_HANDLE || pipe.descriptor_pool_ == VK_NULL_HANDLE) { return; }
  auto const lock = detail::descriptor_pool_access::lock(ctx, pipe.descriptor_pool_);
  vkFreeDescriptorSets(ctx.device(), pipe.descriptor_pool_, 1, &set);
}

auto begin_graphics_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg) -> void
{
  std::array<VkClearValue, graphics_clear_count> const clears = make_clear_values(cfg);
  VkRenderPassBeginInfo rp_begin{};
  rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  rp_begin.renderPass = render_pass;
  rp_begin.framebuffer = framebuffer;
  rp_begin.renderArea.offset = { .x = 0, .y = 0 };
  rp_begin.renderArea.extent = extent;
  rp_begin.clearValueCount = graphics_clear_count;
  rp_begin.pClearValues = clears.data();
  vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
}

namespace {

  auto bind_graphics_draw_state(VkCommandBuffer cmd, graphics_bind const &bind, VkExtent2D extent) -> void
  {
    (void)detail::bind_and_push<detail::set_descriptor_backend>(
      nullptr, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bind, {});

    detail::set_dynamic_viewport_scissor(cmd, extent);
  }

}// namespace

auto record_draw(VkCommandBuffer cmd, graphics_bind const &bind, VkExtent2D extent, std::uint32_t vertex_count) -> void
{
  bind_graphics_draw_state(cmd, bind, extent);
  vkCmdDraw(cmd, vertex_count, 1, 0, 0);
}

auto record_draw(VkCommandBuffer cmd, graphics_bind const &bind, VkExtent2D extent, mesh_draw const &drawn) -> void
{
  bind_graphics_draw_state(cmd, bind, extent);
  VkDeviceSize const vertex_offset = 0;
  vkCmdBindVertexBuffers(cmd, 0, 1, &drawn.vertex_buffer_, &vertex_offset);
  vkCmdBindIndexBuffer(cmd, drawn.index_buffer_, 0, VK_INDEX_TYPE_UINT32);
  vkCmdDrawIndexed(cmd, drawn.index_count_, 1, drawn.first_index_, 0, 0);
}

auto record_draw_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg,
  graphics_bind const &bind,
  std::uint32_t vertex_count) -> void
{
  begin_graphics_pass(cmd, render_pass, framebuffer, extent, cfg);
  record_draw(cmd, bind, extent, vertex_count);
  end_graphics_pass(cmd);
}

auto record_draw_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  graphics_pipeline_config const &cfg,
  graphics_bind const &bind,
  mesh_draw const &drawn) -> void
{
  begin_graphics_pass(cmd, render_pass, framebuffer, extent, cfg);
  record_draw(cmd, bind, extent, drawn);
  end_graphics_pass(cmd);
}

auto owned::graphics_pipeline::reset() noexcept -> void
{
  if (ctx_ != nullptr && resources_ != nullptr) { destroy(*ctx_, *resources_); }
  resources_.reset();
  descriptor_set_ = VK_NULL_HANDLE;
  resources_table_ = {};
  ctx_ = nullptr;
}

auto detail::make_graphics_pipeline_spirv_factory::operator()() -> result<::vkexec::owned::graphics_pipeline>
{ return ::vkexec::make_graphics_pipeline(*ctx_, render_pass_, cfg_, vertex_spirv_, fragment_spirv_, buffers_); }

auto detail::make_graphics_pipeline_resources_factory::operator()() -> result<::vkexec::owned::graphics_pipeline>
{
  VKEXEC_TRY_ASSIGN(owned, create(*ctx_, render_pass_, cfg_, vertex_spirv_, fragment_spirv_, resources_));
  auto bound = bind_graphics_resources(*ctx_, owned, resources_);
  if (!bound) {
    destroy(*ctx_, owned);
    return fail(bound);
  }
  return owned::graphics_pipeline::make(
    *ctx_, std::make_unique<handles::graphics_pipeline>(owned), bound->set_, std::move(resources_));
}

auto owned::graphics_pipeline::record_draw(VkCommandBuffer cmd, VkExtent2D extent, std::uint32_t vertex_count) const
  -> void
{ vkexec::record_draw(cmd, bind(), extent, vertex_count); }

auto owned::graphics_pipeline::record_draw(VkCommandBuffer cmd, VkExtent2D extent, mesh_draw const &drawn) const -> void
{ vkexec::record_draw(cmd, bind(), extent, drawn); }

auto owned::graphics_pipeline::record_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  std::uint32_t vertex_count) const -> void
{ record_draw_pass(cmd, render_pass, framebuffer, extent, resources_->cfg_, bind(), vertex_count); }

auto owned::graphics_pipeline::record_pass(VkCommandBuffer cmd,
  VkRenderPass render_pass,
  VkFramebuffer framebuffer,
  VkExtent2D extent,
  mesh_draw const &drawn) const -> void
{ record_draw_pass(cmd, render_pass, framebuffer, extent, resources_->cfg_, bind(), drawn); }

}// namespace vkexec
