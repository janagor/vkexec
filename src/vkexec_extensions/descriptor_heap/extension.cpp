#include <vkexec/detail/capability_id.hpp>
#include <vkexec/detail/vk_bootstrap_feature.hpp>
#include <vkexec_extensions/descriptor_heap/extension.hpp>
#include <vkexec_extensions/descriptor_heap/procs.hpp>

#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/feature.hpp>

#include <vkexec/context.hpp>
#include <vkexec/vulkan_requirements.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec::ext {

auto extension_traits<descriptor_heap>::available(context const &ctx) -> bool
{ return descriptor_heap_available(descriptor_heap_procs_for(ctx)); }

auto extension_traits<descriptor_heap>::configure(vulkan_requirements &req) -> void
{
  feat::configure<feat::buffer_device_address>(req);

  VkPhysicalDeviceDescriptorHeapFeaturesEXT features_heap{};
  features_heap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT;
  features_heap.descriptorHeap = VK_TRUE;

  VkPhysicalDeviceShaderUntypedPointersFeaturesKHR features_untyped{};
  features_untyped.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR;
  features_untyped.shaderUntypedPointers = VK_TRUE;

  req.optional_device_extensions_.push_back(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
  req.optional_device_extensions_.push_back(VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME);
  ::vkexec::detail::enable_extension_feature_if_present(req, features_heap);
  ::vkexec::detail::enable_extension_feature_if_present(
    req, features_untyped, ::vkexec::detail::capability_id::shader_untyped_pointers);
}

}// namespace vkexec::ext
