#ifndef VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_VALIDATION_HPP
#define VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_VALIDATION_HPP

#include <vkexec/detail/resource_state_tracker_helpers.hpp>

namespace vkexec::detail {

template<class Access>
[[nodiscard]] inline auto frontier_handoff_queue(access_frontier<Access> const &frontier) -> VkQueue
{
  if (!frontier.readers_.empty()) { return frontier.readers_.back().queue_; }
  if (frontier.anchor_) { return frontier.anchor_->queue_; }
  return VK_NULL_HANDLE;
}

[[nodiscard]] inline auto clamp_image_region(image_region &region, image_extent const &extent) -> status
{
  if (region.mips_.begin_ >= extent.mip_levels_ || (region.mips_.end_ && *region.mips_.end_ > extent.mip_levels_)
      || region.layers_.begin_ >= extent.array_layers_
      || (region.layers_.end_ && *region.layers_.end_ > extent.array_layers_)) {
    return fail(errc::invalid_argument, "graph image range exceeds registered extent");
  }
  if (!region.mips_.end_) { region.mips_.end_ = extent.mip_levels_; }
  if (!region.layers_.end_) { region.layers_.end_ = extent.array_layers_; }
  return {};
}

[[nodiscard]] inline auto clamp_buffer_range(buffer_range &range, VkDeviceSize size) -> status
{
  if (range.begin_ >= size || (range.end_ && *range.end_ > size)) {
    return fail(errc::invalid_argument, "graph buffer range exceeds registered extent");
  }
  if (!range.end_) { range.end_ = size; }
  return {};
}

[[nodiscard]] inline auto reject_mixed_aspect_declarations(std::vector<image_region_state> const &states,
  image_region const &region) -> status
{
  if (std::ranges::any_of(states, [&region](image_region_state const &state) -> bool {
        return (state.region_.aspects_ & region.aspects_) != 0 && state.region_.aspects_ != region.aspects_;
      })) {
    return fail(errc::unsupported, "cannot mix coupled and separate depth/stencil declarations for one image");
  }
  return {};
}

[[nodiscard]] inline auto validate_image_use_conflicts(std::vector<image_region_state> const &regions,
  image_region const &region,
  image_use const &declaration,
  std::size_t step,
  std::uint32_t family,
  VkQueue queue,
  bool exclusive,
  usage_scope next,
  usage_scope after,
  bool render_pass_transition) -> status
{
  for (auto const &state : regions) {
    if (!overlaps(state.region_, region)) { continue; }
    auto const &frontier = state.accesses_;
    if (!frontier.anchor_ && frontier.readers_.empty()) {
      if (declaration.access_ != resource_access::write && declaration.initial_layout_ == VK_IMAGE_LAYOUT_UNDEFINED) {
        return fail(errc::invalid_argument, "first graph image read requires an initial layout");
      }
      continue;
    }
    bool const compatible_read = declaration.access_ == resource_access::read && (!exclusive || state.family_ == family)
                                 && state.layout_ == next.layout_ && after.layout_ == next.layout_
                                 && !render_pass_transition;
    auto const conflicts = [step, queue, compatible_read](tracked_image const &access) -> bool {
      return access.step_ == step
             && (!compatible_read || access.access_ != resource_access::read || access.queue_ != queue);
    };
    if ((frontier.anchor_ && frontier.anchor_->step_ == step) || std::ranges::any_of(frontier.readers_, conflicts)) {
      return fail(errc::invalid_argument, "overlapping image uses in one pass require one combined declaration");
    }
  }
  return {};
}

[[nodiscard]] inline auto validate_buffer_use_conflicts(std::vector<buffer_region_state> const &regions,
  buffer_range range,
  buffer_use const &declaration,
  std::size_t step,
  std::uint32_t family,
  VkQueue queue) -> status
{
  for (auto const &region : regions) {
    if (!overlaps(region.range_, range)) { continue; }
    auto const conflicts = [declaration, step, family, queue](tracked_buffer const &access) -> bool {
      return access.step_ == step
             && (access.access_ != resource_access::read || declaration.access_ != resource_access::read
                 || access.family_ != family || access.queue_ != queue);
    };
    if ((region.accesses_.anchor_ && region.accesses_.anchor_->step_ == step)
        || std::ranges::any_of(region.accesses_.readers_, conflicts)) {
      return fail(errc::invalid_argument, "overlapping buffer uses in one pass require one combined declaration");
    }
  }
  return {};
}

template<class Access>
[[nodiscard]] inline auto source_scope(access_frontier<Access> const &frontier, VkQueue queue) -> usage_scope
{
  usage_scope combined{};
  auto const include = [&combined, queue](Access const &access) -> void {
    if (access.queue_ == VK_NULL_HANDLE || queue == VK_NULL_HANDLE || access.queue_ == queue) {
      combined.stage_ |= access.scope_.stage_;
      combined.access_ |= access.scope_.access_;
    }
  };
  if (frontier.readers_.empty()) {
    if (frontier.anchor_) { include(*frontier.anchor_); }
  } else {
    for (auto const &reader : frontier.readers_) { include(reader); }
  }
  return combined;
}

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_VALIDATION_HPP
