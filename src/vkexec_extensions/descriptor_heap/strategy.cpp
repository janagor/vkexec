#include <vkexec_extensions/descriptor_heap/strategy.hpp>

#include "detail/strategy.hpp"

#include <vkexec_extensions/descriptor_heap/descriptor_heap.hpp>
#include <vkexec_extensions/descriptor_heap/push_data.hpp>
#include <vkexec_extensions/descriptor_heap/resource_table.hpp>

#include <vkexec/context.hpp>
#include <vkexec/detail/bind_resources.hpp>
#include <vkexec/detail/descriptor_table_backend.hpp>
#include <vkexec/detail/lower_and_bind_push.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec/result.hpp>
#include <vkexec/submit_scope.hpp>

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vkexec::detail {

namespace {

  [[nodiscard]] auto descriptor_destination(std::span<std::byte> bytes,
    std::size_t descriptor_size,
    std::size_t descriptor_stride,
    std::uint32_t index) -> result<std::span<std::byte>>
  {
    if (descriptor_size == 0 || descriptor_stride == 0) {
      return fail(errc::invalid_argument, "heap descriptor sizes must be non-zero");
    }
    if (index > std::numeric_limits<std::size_t>::max() / descriptor_stride) {
      return fail(errc::invalid_argument, "heap descriptor index overflows mapped range");
    }
    std::size_t const offset = static_cast<std::size_t>(index) * descriptor_stride;
    if (offset > bytes.size() || descriptor_size > bytes.size() - offset) {
      return fail(errc::invalid_argument, "heap descriptor index is outside mapped range");
    }
    return bytes.subspan(offset, descriptor_size);
  }

  struct lower_positions
  {
    std::size_t resource_{ 0 };
    std::size_t image_{ 0 };
    std::size_t sampler_{ 0 };
  };

  [[nodiscard]] auto lower_entry(context &ctx,
    resource_binding const &entry,
    heap_table_lower_env const &env,
    lower_positions &positions) -> result<std::uint32_t>
  {
    switch (entry.resource_.kind_) {
    case resource_kind::storage_buffer: {
      std::uint32_t const index = env.indices_.subspan(positions.resource_).front();
      VKEXEC_TRY_ASSIGN(destination,
        descriptor_destination(env.resource_heap_bytes_, env.buffer_descriptor_size_, env.descriptor_stride_, index));
      VkBufferDeviceAddressInfo address_info{};
      address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
      address_info.buffer = entry.resource_.buffer_;
      VkDeviceAddress const address = vkGetBufferDeviceAddress(ctx.device(), &address_info);
      VKEXEC_TRY(write_storage_buffer_descriptor(ctx, address, entry.resource_.byte_size_, destination));
      ++positions.resource_;
      return index;
    }
    case resource_kind::storage_image:
    case resource_kind::sampled_image: {
      std::uint32_t const index = env.indices_.subspan(positions.resource_).front();
      VKEXEC_TRY_ASSIGN(destination,
        descriptor_destination(env.resource_heap_bytes_, env.image_descriptor_size_, env.descriptor_stride_, index));
      VkImageViewCreateInfo const &view_info = env.image_view_infos_.subspan(positions.image_).front();
      if (entry.resource_.kind_ == resource_kind::storage_image) {
        VKEXEC_TRY(write_storage_image_descriptor(ctx, view_info, entry.resource_.image_layout_, destination));
      } else {
        VKEXEC_TRY(write_sampled_image_descriptor(ctx, view_info, entry.resource_.image_layout_, destination));
      }
      ++positions.resource_;
      ++positions.image_;
      return index;
    }
    case resource_kind::sampler: {
      std::uint32_t const index = env.sampler_indices_.subspan(positions.sampler_).front();
      VKEXEC_TRY_ASSIGN(destination,
        descriptor_destination(
          env.sampler_heap_bytes_, env.sampler_descriptor_size_, env.sampler_descriptor_stride_, index));
      VkSamplerCreateInfo const &sampler_info = env.sampler_infos_.subspan(positions.sampler_).front();
      VKEXEC_TRY(write_sampler_descriptor(ctx, sampler_info, destination));
      ++positions.sampler_;
      return index;
    }
    }
    return fail(errc::invalid_argument, "resource_table contains an unknown resource kind");
  }

}// namespace

auto heap_descriptor_backend::lower(context &ctx,
  [[maybe_unused]] handles::compute_pipeline const &pipe,
  resource_table const &table,
  lower_env const &env) -> result<bound_type>
{
  auto const sampler_count = static_cast<std::size_t>(std::ranges::count_if(table.entries(),
    [](resource_binding const &entry) -> bool { return entry.resource_.kind_ == resource_kind::sampler; }));
  auto const image_count =
    static_cast<std::size_t>(std::ranges::count_if(table.entries(), [](resource_binding const &entry) -> bool {
      return entry.resource_.kind_ == resource_kind::storage_image
             || entry.resource_.kind_ == resource_kind::sampled_image;
    }));
  if (env.indices_.size() != table.size() - sampler_count || env.sampler_indices_.size() != sampler_count) {
    return fail(errc::invalid_argument, "heap descriptor indices must match resource kinds");
  }
  if (env.image_view_infos_.size() != image_count || env.sampler_infos_.size() != sampler_count) {
    return fail(errc::invalid_argument, "heap descriptor create infos must match resource kinds");
  }

  std::vector<heap_index_binding> lowered;
  lowered.reserve(table.size());
  lower_positions positions{};
  for (resource_binding const &entry : table.entries()) {
    if (std::ranges::any_of(
          lowered, [&entry](heap_index_binding const &existing) -> bool { return existing.slot_ == entry.slot_; })) {
      return fail(errc::invalid_argument, "resource_table contains duplicate logical slots");
    }
    VKEXEC_TRY_ASSIGN(index, lower_entry(ctx, entry, env, positions));
    lowered.push_back(heap_index_binding{ .slot_ = entry.slot_, .index_ = index });
  }
  return heap_index_map{ std::move(lowered) };
}

auto heap_descriptor_backend::push_bytes(context const *ctx,
  VkCommandBuffer cmd,
  [[maybe_unused]] VkPipelineBindPoint bind_point,
  std::span<std::byte const> bytes) -> status
{
  if (bytes.empty()) { return {}; }
  if (ctx == nullptr) { return fail(errc::invalid_argument, "heap descriptor push requires a context"); }
  return cmd_push_data(*ctx, cmd, bytes);
}

static_assert(descriptor_table_backend<heap_descriptor_backend>);

}// namespace vkexec::detail

namespace vkexec {

namespace detail {
  struct descriptor_heap_bind_resources_step_state : bound_release_state<heap_descriptor_backend>
  {
  };
}// namespace detail

auto make_descriptor_heap_bind_resources_step(descriptor_heap_t /*strategy*/,
  handles::compute_pipeline const &pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte const> push) -> descriptor_heap_runtime_bind_resources_step
{
  return descriptor_heap_runtime_bind_resources_step{
    .pipe_ = &pipe,
    .table_ = table,
    .env_ = env,
    .push_ = std::vector<std::byte>(push.begin(), push.end()),
    .state_ = {},
  };
}

auto detail::record_descriptor_heap_bind_resources_step(context &ctx,
  VkCommandBuffer cmd,
  handles::compute_pipeline const *pipe,
  resource_table const &table,
  heap_table_lower_env env,
  std::span<std::byte const> push,
  std::shared_ptr<descriptor_heap_bind_resources_step_state> &state) -> status
{
  using backend = heap_descriptor_backend;
  if (pipe == nullptr) { return fail(errc::invalid_argument, "bind_resources requires a pipeline"); }
  if (!state) {
    state = std::make_shared<descriptor_heap_bind_resources_step_state>();
  } else {
    state->release();
  }
  auto lowered = lower_and_bind_push<backend>(ctx, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, *pipe, table, env, push);
  if (!lowered) { return fail(lowered); }
  state->state_ = detail::context_access::state(ctx);
  state->pipe_ = pipe;
  state->bound_.emplace(expected_take(lowered));
  return {};
}

auto detail::release_descriptor_heap_bind_resources_step(
  std::shared_ptr<descriptor_heap_bind_resources_step_state> const &state) -> void
{
  if (state) { state->release(); }
}

auto descriptor_heap_runtime_bind_resources_step::record(context &ctx,
  VkCommandBuffer cmd,
  [[maybe_unused]] detail::pass_cleanup &cleanup) -> status
{
  return detail::record_descriptor_heap_bind_resources_step(
    ctx, cmd, pipe_, table_, env_, std::span<std::byte const>{ push_ }, state_);
}

auto descriptor_heap_runtime_bind_resources_step::after_gpu() const -> void
{ detail::release_descriptor_heap_bind_resources_step(state_); }

auto heap_index_map::index_for(std::uint32_t slot) const noexcept -> std::optional<std::uint32_t>
{
  auto const found =
    std::ranges::find_if(entries_, [slot](heap_index_binding const &entry) -> bool { return entry.slot_ == slot; });
  if (found != entries_.end()) { return found->index_; }
  return std::nullopt;
}

}// namespace vkexec
