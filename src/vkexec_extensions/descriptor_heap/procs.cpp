#include <vkexec_extensions/descriptor_heap/procs.hpp>

#include <vkexec/context.hpp>
#include <vkexec/device_proc.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec {

auto load_descriptor_heap_procs(VkDevice device) -> descriptor_heap_procs
{
  descriptor_heap_procs procs{};
  procs.write_resource_descriptors_ =
    resolve_device_proc<PFN_vkWriteResourceDescriptorsEXT>(device, "vkWriteResourceDescriptorsEXT");
  procs.write_sampler_descriptors_ =
    resolve_device_proc<PFN_vkWriteSamplerDescriptorsEXT>(device, "vkWriteSamplerDescriptorsEXT");
  procs.cmd_bind_resource_heap_ = resolve_device_proc<PFN_vkCmdBindResourceHeapEXT>(device, "vkCmdBindResourceHeapEXT");
  procs.cmd_bind_sampler_heap_ = resolve_device_proc<PFN_vkCmdBindSamplerHeapEXT>(device, "vkCmdBindSamplerHeapEXT");
  procs.cmd_push_data_ = resolve_device_proc<PFN_vkCmdPushDataEXT>(device, "vkCmdPushDataEXT");
  return procs;
}

auto descriptor_heap_procs_for(context const &ctx) -> descriptor_heap_procs const &
{ return ctx.cached_extension_procs<descriptor_heap_procs>("VK_EXT_descriptor_heap", load_descriptor_heap_procs); }

auto descriptor_heap_available(descriptor_heap_procs const &procs) -> bool
{
  return procs.write_resource_descriptors_ != nullptr && procs.write_sampler_descriptors_ != nullptr
         && procs.cmd_bind_resource_heap_ != nullptr && procs.cmd_bind_sampler_heap_ != nullptr
         && procs.cmd_push_data_ != nullptr;
}

}// namespace vkexec
