#ifndef VKEXEC_DETAIL_SYNCHRONIZATION_HPP
#define VKEXEC_DETAIL_SYNCHRONIZATION_HPP

#include <vkexec/result.hpp>

#include <vulkan/vulkan_core.h>

namespace vkexec::detail {

[[nodiscard]] auto legacy_scope_stage(VkPipelineStageFlags stage, VkAccessFlags access, bool source)
  -> result<VkPipelineStageFlags>;
[[nodiscard]] auto validate_scope(VkPipelineStageFlags stage, VkAccessFlags access) -> status;

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_SYNCHRONIZATION_HPP
