#ifndef VKEXEC_EXAMPLES_NATIVE_DESCRIPTORS_HPP
#define VKEXEC_EXAMPLES_NATIVE_DESCRIPTORS_HPP

#include "example_error.hpp"

#include <vkexec/detail/error_helpers.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vkexec::examples {

inline auto check_vk_result(VkResult result, char const *call) -> void
{
  if (result != VK_SUCCESS) {
#if VKEXEC_HAS_EXCEPTIONS
    throw_example_error(vkexec::detail::make_vk_error(result, call));
#else
    abort_with_error(vkexec::detail::make_vk_error(result, call));
#endif
  }
}

// The examples use one descriptor per binding, in shader binding order.
struct descriptor_binding
{
  VkDescriptorType type_{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };
  VkDescriptorBufferInfo buffer_{};
  VkDescriptorImageInfo image_{};
};

[[nodiscard]] inline auto storage_buffer(VkBuffer buffer, VkDeviceSize bytes) -> descriptor_binding
{ return { .type_ = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .buffer_ = { .buffer = buffer, .offset = 0, .range = bytes } }; }

[[nodiscard]] inline auto sampled_image(VkImageView view) -> descriptor_binding
{
  return { .type_ = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    .image_ = {
      .sampler = VK_NULL_HANDLE, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } };
}

[[nodiscard]] inline auto storage_image(VkImageView view) -> descriptor_binding
{
  return { .type_ = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    .image_ = { .sampler = VK_NULL_HANDLE, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL } };
}

[[nodiscard]] inline auto sampler_binding(VkSampler sampler) -> descriptor_binding
{
  return { .type_ = VK_DESCRIPTOR_TYPE_SAMPLER,
    .image_ = { .sampler = sampler, .imageView = VK_NULL_HANDLE, .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED } };
}

[[nodiscard]] inline auto descriptor_types(std::span<descriptor_binding const> bindings)
  -> std::vector<VkDescriptorType>
{
  std::vector<VkDescriptorType> types;
  types.reserve(bindings.size());
  for (auto const &binding : bindings) { types.push_back(binding.type_); }
  return types;
}

struct descriptor_sets
{
  explicit descriptor_sets(VkDevice device) noexcept : device_(device) {}
  descriptor_sets(descriptor_sets const &) = delete;
  auto operator=(descriptor_sets const &) -> descriptor_sets & = delete;
  descriptor_sets(descriptor_sets &&) = delete;
  auto operator=(descriptor_sets &&) -> descriptor_sets & = delete;
  ~descriptor_sets()
  {
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
  }

  auto initialize(std::span<VkDescriptorType const> types, VkShaderStageFlags stages, std::uint32_t max_sets) -> void
  {
    if (types.empty()) { return; }
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorPoolSize> sizes;
    for (auto const type : types) {
      bindings.push_back({ .binding = static_cast<std::uint32_t>(bindings.size()),
        .descriptorType = type,
        .descriptorCount = 1,
        .stageFlags = stages,
        .pImmutableSamplers = nullptr });
      auto found = std::ranges::find(sizes, type, &VkDescriptorPoolSize::type);
      if (found != sizes.end()) {
        found->descriptorCount += max_sets;
      } else {
        sizes.push_back({ .type = type, .descriptorCount = max_sets });
      }
    }

    VkDescriptorSetLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
    layout.pBindings = bindings.data();
    check_vk_result(vkCreateDescriptorSetLayout(device_, &layout, nullptr, &layout_), "vkCreateDescriptorSetLayout");

    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool.maxSets = max_sets;
    pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pool.pPoolSizes = sizes.data();
    check_vk_result(vkCreateDescriptorPool(device_, &pool, nullptr, &pool_), "vkCreateDescriptorPool");
  }

  [[nodiscard]] auto allocate(std::span<descriptor_binding const> bindings) const -> VkDescriptorSet
  {
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(bindings.size());
    for (auto const &binding : bindings) {
      VkWriteDescriptorSet write{};
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstBinding = static_cast<std::uint32_t>(writes.size());
      write.descriptorCount = 1;
      write.descriptorType = binding.type_;
      write.pBufferInfo = &binding.buffer_;
      write.pImageInfo = &binding.image_;
      writes.push_back(write);
    }
    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout_;
    VkDescriptorSet set{ VK_NULL_HANDLE };
    check_vk_result(vkAllocateDescriptorSets(device_, &alloc, &set), "vkAllocateDescriptorSets");
    for (auto &write : writes) { write.dstSet = set; }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return set;
  }

  VkDevice device_;
  VkDescriptorSetLayout layout_{ VK_NULL_HANDLE };
  VkDescriptorPool pool_{ VK_NULL_HANDLE };
};

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_NATIVE_DESCRIPTORS_HPP
