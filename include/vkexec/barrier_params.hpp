#ifndef VKEXEC_BARRIER_PARAMS_HPP
#define VKEXEC_BARRIER_PARAMS_HPP

#include <vulkan/vulkan.h>

#include <cstdint>

namespace vkexec {

//! Parameters for a global memory dependency recorded with `memory_barrier`.
struct memory_barrier_params
{
  VkPipelineStageFlags src_stage_{ 0 };
  VkPipelineStageFlags dst_stage_{ 0 };
  VkAccessFlags src_access_{ 0 };
  VkAccessFlags dst_access_{ 0 };
};

//! Parameters for a buffer dependency recorded with `buffer_barrier`.
struct buffer_barrier_params
{
  VkBuffer buffer_{ VK_NULL_HANDLE };
  VkDeviceSize offset_{ 0 };
  VkDeviceSize size_{ VK_WHOLE_SIZE };
  VkPipelineStageFlags src_stage_{ 0 };
  VkPipelineStageFlags dst_stage_{ 0 };
  VkAccessFlags src_access_{ 0 };
  VkAccessFlags dst_access_{ 0 };
  std::uint32_t src_queue_family_{ VK_QUEUE_FAMILY_IGNORED };
  std::uint32_t dst_queue_family_{ VK_QUEUE_FAMILY_IGNORED };
};

//! Parameters for an image dependency or layout transition.
struct image_barrier_params
{
  VkImage image_{ VK_NULL_HANDLE };
  VkImageSubresourceRange range_{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = 1,
    .baseArrayLayer = 0,
    .layerCount = 1,
  };
  VkImageLayout old_layout_{ VK_IMAGE_LAYOUT_UNDEFINED };
  VkImageLayout new_layout_{ VK_IMAGE_LAYOUT_GENERAL };
  VkPipelineStageFlags src_stage_{ 0 };
  VkPipelineStageFlags dst_stage_{ 0 };
  VkAccessFlags src_access_{ 0 };
  VkAccessFlags dst_access_{ 0 };
  std::uint32_t src_queue_family_{ VK_QUEUE_FAMILY_IGNORED };
  std::uint32_t dst_queue_family_{ VK_QUEUE_FAMILY_IGNORED };
};

}// namespace vkexec

#endif// VKEXEC_BARRIER_PARAMS_HPP
