#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/detail/descriptor_backend.hpp>
#include <vkexec/detail/pass_steps.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/detail/record_with_binding.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan_core.h>

#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/submission_id.hpp"

namespace vkexec {

namespace detail {

  auto allocate_submission_id() noexcept -> std::uint64_t
  {
    static std::atomic<std::uint64_t> next_id{ first_submission_id };
    return next_id.fetch_add(1, std::memory_order_relaxed);
  }

  auto record_sync(context &facade,
    VkCommandBuffer cmd,
    std::vector<image_barrier_params> const &images,
    std::vector<buffer_barrier_params> const &buffers) -> status
  {
    for (auto const &barrier : images) { VKEXEC_TRY(image_barrier(facade, cmd, barrier)); }
    for (auto const &barrier : buffers) { VKEXEC_TRY(buffer_barrier(facade, cmd, barrier)); }
    return {};
  }

}// namespace detail

namespace {

  [[nodiscard]] auto binding_index(handles::compute_pipeline const &pipe, std::uint32_t slot)
    -> std::optional<std::size_t>
  {
    if (pipe.binding_slots_.empty()) { return slot; }
    auto const found = std::ranges::find(pipe.binding_slots_, slot);
    if (found == pipe.binding_slots_.end()) { return std::nullopt; }
    return static_cast<std::size_t>(found - pipe.binding_slots_.begin());
  }

  [[nodiscard]] auto resource_access_for(buffer_access access) noexcept -> resource_access
  {
    switch (access) {
    case buffer_access::readonly:
      return resource_access::read;
    case buffer_access::writeonly:
      return resource_access::write;
    case buffer_access::readwrite:
      return resource_access::read_write;
    }
    return resource_access::read_write;
  }

  auto append_resource_use(compute_bind &bind, resource_ref const &resource, buffer_access binding_access) -> void
  {
    if (resource.kind_ == resource_kind::sampler) { return; }
    if (resource.kind_ == resource_kind::sampled_image && binding_access != buffer_access::readonly) {
      bind.metadata_ = resource_metadata_state::partial;
      return;
    }
    if (resource.kind_ == resource_kind::storage_buffer) {
      if (resource.buffer_ == VK_NULL_HANDLE || resource.byte_size_ == 0) {
        bind.metadata_ = resource_metadata_state::partial;
        return;
      }
      bind.buffers_.push_back(buffer_use{ .buffer_ = resource.buffer_,
        .size_ = resource.byte_size_,
        .usage_ = buffer_usage::storage_compute,
        .access_ = resource_access_for(binding_access) });
      return;
    }
    if (resource.image_ == VK_NULL_HANDLE || resource.image_range_.aspectMask == 0) {
      bind.metadata_ = resource_metadata_state::partial;
      return;
    }
    bind.images_.push_back(image_use{ .image_ = resource.image_,
      .range_ = resource.image_range_,
      .usage_ =
        resource.kind_ == resource_kind::sampled_image ? image_usage::sampled_compute : image_usage::storage_compute,
      .access_ =
        resource.kind_ == resource_kind::sampled_image ? resource_access::read : resource_access_for(binding_access),
      .initial_layout_ = resource.initial_layout_,
      .layout_ = resource.image_layout_ });
  }

}// namespace

auto bind_compute(handles::compute_pipeline const &pipe, VkDescriptorSet set) -> compute_bind
{
  return compute_bind{ .pipeline_ = pipe.pipeline_,
    .layout_ = pipe.pipeline_layout_,
    .set_ = set,
    .images_ = {},
    .buffers_ = {},
    .metadata_ = !pipe.opaque_descriptors_ && pipe.binding_count_ == 0 && pipe.binding_accesses_.empty()
                   ? resource_metadata_state::complete
                   : resource_metadata_state::none };
}

auto bind_compute(handles::compute_pipeline const &pipe, VkDescriptorSet set, resource_table const &table)
  -> compute_bind
{
  auto bind = bind_compute(pipe, set);
  bind.metadata_ = !pipe.opaque_descriptors_ && pipe.binding_count_ == pipe.binding_accesses_.size()
                       && pipe.binding_accesses_.size() == table.size()
                       && (pipe.binding_kinds_.empty() || pipe.binding_kinds_.size() == pipe.binding_accesses_.size())
                     ? resource_metadata_state::complete
                     : resource_metadata_state::partial;
  std::vector<bool> seen(pipe.binding_accesses_.size());
  for (auto const &entry : table.entries()) {
    auto const index = binding_index(pipe, entry.slot_);
    if (!index || *index >= seen.size() || seen.at(*index)) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    seen.at(*index) = true;
    if (!pipe.binding_kinds_.empty() && *index >= pipe.binding_kinds_.size()) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    resource_kind const expected_kind =
      pipe.binding_kinds_.empty() ? resource_kind::storage_buffer : pipe.binding_kinds_.at(*index);
    if (expected_kind != entry.resource_.kind_) {
      bind.metadata_ = resource_metadata_state::partial;
      continue;
    }
    append_resource_use(bind, entry.resource_, pipe.binding_accesses_.at(*index));
  }
  if (std::ranges::find(seen, false) != seen.end()) { bind.metadata_ = resource_metadata_state::partial; }
  return bind;
}

auto record_pass(VkCommandBuffer cmd,
  compute_bind const &bind,
  void const *push,
  std::uint32_t push_bytes,
  dispatch groups) -> void
{
  auto const *const bytes = static_cast<std::byte const *>(push);
  std::span<std::byte const> const push_data{ bytes, push_bytes };
  (void)detail::bind_and_push<detail::set_descriptor_backend>(
    nullptr, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bind, push_data);
  vkCmdDispatch(cmd, groups.x_, groups.y_, groups.z_);
}

auto record_pass(VkCommandBuffer cmd,
  compute_bind const &bind,
  void const *push,
  std::uint32_t push_bytes,
  indirect_dispatch groups) -> void
{
  auto const *const bytes = static_cast<std::byte const *>(push);
  std::span<std::byte const> const push_data{ bytes, push_bytes };
  (void)detail::bind_and_push<detail::set_descriptor_backend>(
    nullptr, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bind, push_data);
  vkCmdDispatchIndirect(cmd, groups.buffer_, groups.offset_);
}

auto record_pass(VkCommandBuffer cmd,
  handles::compute_pipeline const &pipe,
  VkDescriptorSet set,
  void const *push,
  std::uint32_t push_bytes,
  dispatch groups) -> void
{ record_pass(cmd, bind_compute(pipe, set), push, push_bytes, groups); }

}// namespace vkexec
