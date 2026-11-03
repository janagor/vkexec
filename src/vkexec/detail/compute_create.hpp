#ifndef VKEXEC_DETAIL_COMPUTE_CREATE_HPP
#define VKEXEC_DETAIL_COMPUTE_CREATE_HPP

#include <vkexec/context.hpp>
#include <vkexec/detail/compute_specialization.hpp>
#include <vkexec/detail/descriptor_backend.hpp>
#include <vkexec/detail/object_synchronization.hpp>
#include <vkexec/detail/shader_module.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

namespace vkexec::detail {

struct compute_create_info
{
  std::span<VkDescriptorSetLayoutBinding const> bindings_;
  std::size_t push_bytes_{ 0 };
  std::span<std::uint32_t const> specialization_;
  std::array<std::uint32_t, 3> local_size_{ default_local_size };
  bool create_binding_objects_{ true };
};

template<descriptor_backend Backend>
auto destroy_compute_resources_with(context const &ctx, handles::compute_pipeline &resources) noexcept -> void
{
  VkDevice device = ctx.device();
  if (resources.pipeline_ != VK_NULL_HANDLE) { vkDestroyPipeline(device, resources.pipeline_, nullptr); }
  if (resources.descriptor_pool_ != VK_NULL_HANDLE) {
    VkDescriptorPool pool = resources.descriptor_pool_;
    auto const lock = descriptor_pool_access::lock(ctx, pool);
    Backend::destroy_binding_objects(device, resources);
  } else {
    Backend::destroy_binding_objects(device, resources);
  }
  if (resources.shader_ != VK_NULL_HANDLE) { vkDestroyShaderModule(device, resources.shader_, nullptr); }
  resources = {};
}

template<descriptor_backend Backend>
[[nodiscard]] auto create_compute_resources_with(context &ctx,
  std::span<std::uint32_t const> spirv,
  compute_create_info const &info,
  std::string_view empty_message) -> result<handles::compute_pipeline>
{
  if (spirv.empty()) { return fail(errc::invalid_argument, std::string(empty_message)); }
  if (std::get<0>(info.local_size_) == 0U || std::get<1>(info.local_size_) == 0U
      || std::get<2>(info.local_size_) == 0U) {
    return fail(errc::invalid_argument, "compute local size dimensions must be greater than zero");
  }

  handles::compute_pipeline resources{};
  resources.binding_count_ = static_cast<std::uint32_t>(info.bindings_.size());
  resources.push_bytes_ = info.push_bytes_;
  resources.local_size_ = info.local_size_;
  VkDevice device = ctx.device();

  auto shader = create_shader_module(device, spirv);
  if (!shader) { return fail(shader); }
  resources.shader_ = expected_take(shader);

  descriptor_layout_info const layout_info{ .bindings_ = info.bindings_,
    .push_stages_ = VK_SHADER_STAGE_COMPUTE_BIT,
    .push_bytes_ = static_cast<std::uint32_t>(info.push_bytes_),
    .create_set_layout_ = info.create_binding_objects_,
    .create_pool_ = info.create_binding_objects_ };
  if (auto created = Backend::create_set_and_pipeline_layout(device, resources, layout_info); !created) {
    destroy_compute_resources_with<Backend>(ctx, resources);
    return fail(created);
  }

  auto const specialization = make_uint32_specialization(info.specialization_);
  VkPipelineCreateFlags2CreateInfo flags_info{};
  flags_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
  flags_info.flags = Backend::pipeline_create_flags();

  // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.pNext = flags_info.flags == 0 ? nullptr : &flags_info;
  pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline_info.stage.module = resources.shader_;
  pipeline_info.stage.pName = "main";
  pipeline_info.stage.pSpecializationInfo = specialization.get();
  pipeline_info.layout = resources.pipeline_layout_;
  if (VkResult const result =
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &resources.pipeline_);
    result != VK_SUCCESS) {
    destroy_compute_resources_with<Backend>(ctx, resources);
    return fail(result, "vkCreateComputePipelines failed");
  }

  if (auto created = Backend::create_descriptor_pool(device, resources, layout_info); !created) {
    destroy_compute_resources_with<Backend>(ctx, resources);
    return fail(created);
  }
  if (auto registered = descriptor_pool_access::register_owned(ctx, resources.descriptor_pool_); !registered) {
    vkDestroyDescriptorPool(device, resources.descriptor_pool_, nullptr);
    resources.descriptor_pool_ = VK_NULL_HANDLE;
    destroy_compute_resources_with<Backend>(ctx, resources);
    return fail(registered);
  }
  return resources;
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_COMPUTE_CREATE_HPP
