#ifndef VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HPP
#define VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HPP

#include <vkexec/detail/resource_state_tracker_transaction.hpp>

namespace vkexec::detail {
class resource_state_tracker
{
  using batch_transaction = resource_state_tracker_batch_transaction;

  //! Restores the active journal and rolls back uncommitted work on scope exit, including exception unwinding.
  class batch_transaction_guard
  {
    resource_state_tracker *owner_{ nullptr };
    bool committed_{ false };

  public:
    explicit batch_transaction_guard(resource_state_tracker &owner) noexcept : owner_(&owner)
    {
      owner.batch_storage_.buffers_.clear();
      owner.batch_storage_.images_.clear();
      owner.batch_storage_.steps_.clear();
      owner.batch_storage_.buffer_count_ = owner.buffers_.size();
      owner.batch_storage_.image_count_ = owner.images_.size();
      owner.batch_storage_.dependency_count_ = owner.plan_.dependencies_.size();
      owner.batch_storage_.image_use_count_ = owner.plan_.image_uses_.size();
      owner.batch_ = &owner.batch_storage_;
    }

    batch_transaction_guard(batch_transaction_guard const &) = delete;
    auto operator=(batch_transaction_guard const &) -> batch_transaction_guard & = delete;
    batch_transaction_guard(batch_transaction_guard &&) = delete;
    auto operator=(batch_transaction_guard &&) -> batch_transaction_guard & = delete;

    ~batch_transaction_guard() noexcept
    {
      if (!committed_) { rollback(); }
    }

    auto rollback() noexcept -> void
    {
      owner_->batch_ = nullptr;
      owner_->rollback_batch(owner_->batch_storage_);
      owner_->batch_storage_.buffers_.clear();
      owner_->batch_storage_.images_.clear();
      owner_->batch_storage_.steps_.clear();
      committed_ = true;
    }

    auto commit() noexcept -> void
    {
      owner_->batch_ = nullptr;
      owner_->batch_storage_.buffers_.clear();
      owner_->batch_storage_.images_.clear();
      owner_->batch_storage_.steps_.clear();
      committed_ = true;
    }
  };

  resource_sync_plan plan_;
  std::vector<tracked_image_resource> images_;
  std::vector<tracked_buffer_resource> buffers_;
  batch_transaction batch_storage_{};
  batch_transaction *batch_{ nullptr };

  auto remember_buffer(std::size_t index) -> void
  {
    if (batch_ == nullptr || index >= batch_->buffer_count_) { return; }
    if (std::ranges::find_if(batch_->buffers_,
          [index](batch_transaction::buffer_checkpoint const &entry) -> bool { return entry.index_ == index; })
        != batch_->buffers_.end()) {
      return;
    }
    batch_->buffers_.push_back(batch_transaction::buffer_checkpoint{ .index_ = index, .prior_ = buffers_.at(index) });
  }

  auto remember_image(std::size_t index) -> void
  {
    if (batch_ == nullptr || index >= batch_->image_count_) { return; }
    if (std::ranges::find_if(batch_->images_,
          [index](batch_transaction::image_checkpoint const &entry) -> bool { return entry.index_ == index; })
        != batch_->images_.end()) {
      return;
    }
    batch_->images_.push_back(batch_transaction::image_checkpoint{ .index_ = index, .prior_ = images_.at(index) });
  }

  auto remember_step(std::size_t step) -> void
  {
    if (batch_ == nullptr) { return; }
    if (std::ranges::find_if(batch_->steps_,
          [step](batch_transaction::step_checkpoint const &entry) -> bool { return entry.step_ == step; })
        != batch_->steps_.end()) {
      return;
    }
    auto const &point = plan_.steps_.at(step);
    batch_->steps_.push_back(batch_transaction::step_checkpoint{ .step_ = step,
      .buffers_before_ = point.buffers_before_.size(),
      .buffers_after_ = point.buffers_after_.size(),
      .images_before_ = point.images_before_.size(),
      .images_after_ = point.images_after_.size() });
  }

  //! Restores plan vectors by shrinking and replaces checkpointed resources; operations must not throw.
  auto rollback_batch(batch_transaction &batch) noexcept -> void
  {
    plan_.dependencies_.resize(batch.dependency_count_);
    plan_.image_uses_.resize(batch.image_use_count_);
    for (auto const &step : batch.steps_) {
      auto &point = plan_.steps_.at(step.step_);
      point.buffers_before_.resize(step.buffers_before_);
      point.buffers_after_.resize(step.buffers_after_);
      point.images_before_.resize(step.images_before_);
      point.images_after_.resize(step.images_after_);
    }
    for (auto &buffer : std::views::reverse(batch.buffers_)) { buffers_.at(buffer.index_) = std::move(buffer.prior_); }
    buffers_.resize(batch.buffer_count_);
    for (auto &image : std::views::reverse(batch.images_)) { images_.at(image.index_) = std::move(image.prior_); }
    images_.resize(batch.image_count_);
  }

  auto add_dependency(std::size_t source, std::size_t destination) -> void
  {
    auto const edge = std::pair{ source, destination };
    if (source != destination && std::ranges::find(plan_.dependencies_, edge) == plan_.dependencies_.end()) {
      plan_.dependencies_.push_back(edge);
    }
  }

  template<class Access> auto depend_on_frontier(access_frontier<Access> const &frontier, std::size_t step) -> void
  {
    if (frontier.readers_.empty()) {
      if (frontier.anchor_) { add_dependency(frontier.anchor_->step_, step); }
    } else {
      for (auto const &reader : frontier.readers_) { add_dependency(reader.step_, step); }
    }
  }

  template<class Access>
  [[nodiscard]] auto collapse_frontier_for_transfer(access_frontier<Access> &frontier) -> std::optional<Access>
  {
    if (!frontier.readers_.empty()) {
      Access handoff = frontier.readers_.back();
      for (auto const &reader : frontier.readers_) { add_dependency(reader.step_, handoff.step_); }
      frontier.anchor_ = handoff;
      frontier.readers_.clear();
    }
    return frontier.anchor_;
  }

  auto apply_image_region_uses(std::vector<image_region_state> &regions,
    image_region const &region,
    image_use const &usage,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue,
    bool exclusive,
    usage_scope next,
    usage_scope after,
    bool render_pass_transition) -> void
  {
    for (auto &state : regions) {
      if (!overlaps(state.region_, region)) { continue; }
      auto scoped = usage;
      scoped.range_ = subresource_range(state.region_);
      if (!state.accesses_.anchor_ && state.accesses_.readers_.empty()) {
        first_image_use(state, scoped, step, family, queue, render_pass_transition, next, after);
        continue;
      }
      auto before = next;
      if (render_pass_transition) { before.layout_ = state.layout_; }
      bool const compatible_read = usage.access_ == resource_access::read && (!exclusive || state.family_ == family)
                                   && state.layout_ == before.layout_ && after.layout_ == before.layout_
                                   && !render_pass_transition;
      if (compatible_read) {
        append_compatible_image_reader(state, scoped, step, family, queue, before, after);
      } else {
        advance_image_state(state, scoped, step, family, queue, before, after, exclusive && state.family_ != family);
      }
    }
  }

  auto first_image_use(image_region_state &state,
    image_use usage,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue,
    bool render_pass_transition,
    usage_scope next,
    usage_scope after) -> void
  {
    if (render_pass_transition) { next.layout_ = usage.initial_layout_; }
    if (next.layout_ != VK_IMAGE_LAYOUT_UNDEFINED) {
      remember_step(step);
      resource_allocation_fault::maybe_throw();
      plan_.steps_.at(step).images_before_.push_back(image_barrier_params{ .image_ = usage.image_,
        .range_ = usage.range_,
        .old_layout_ = usage.initial_layout_,
        .new_layout_ = next.layout_,
        .dst_stage_ = next.stage_,
        .dst_access_ = next.access_ });
    }
    auto const first_access =
      tracked_image{ .access_ = usage.access_, .scope_ = after, .step_ = step, .family_ = family, .queue_ = queue };
    bool const imported_read = usage.access_ == resource_access::read && usage.initial_layout_ == next.layout_
                               && after.layout_ == next.layout_ && !render_pass_transition;
    access_frontier<tracked_image> frontier{};
    if (imported_read) {
      frontier.readers_.push_back(first_access);
    } else {
      frontier.anchor_ = first_access;
    }
    state.layout_ = after.layout_;
    state.family_ = family;
    state.accesses_ = std::move(frontier);
  }

  auto append_compatible_image_reader(image_region_state &state,
    image_use usage,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue,
    usage_scope next,
    usage_scope after) -> void
  {
    auto &frontier = state.accesses_;
    if (frontier.anchor_) {
      auto const &anchor = *frontier.anchor_;
      add_dependency(anchor.step_, step);
      if (anchor.access_ != resource_access::read) {
        auto const source = source_scope(access_frontier<tracked_image>{ .anchor_ = anchor, .readers_ = {} }, queue);
        remember_step(step);
        plan_.steps_.at(step).images_before_.push_back(image_barrier_params{ .image_ = usage.image_,
          .range_ = usage.range_,
          .old_layout_ = state.layout_,
          .new_layout_ = next.layout_,
          .src_stage_ = source.stage_,
          .dst_stage_ = next.stage_,
          .src_access_ = source.access_,
          .dst_access_ = next.access_ });
      }
    }
    auto const reader =
      tracked_image{ .access_ = usage.access_, .scope_ = after, .step_ = step, .family_ = family, .queue_ = queue };
    if (std::ranges::find(frontier.readers_, reader) == frontier.readers_.end()) {
      frontier.readers_.push_back(reader);
    }
  }

  auto advance_image_state(image_region_state &state,
    image_use usage,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue,
    usage_scope next,
    usage_scope after,
    bool transfer) -> void
  {
    auto &frontier = state.accesses_;
    depend_on_frontier(frontier, step);
    if (transfer) {
      auto *const handoff_queue = frontier_handoff_queue(frontier);
      auto const source = source_scope(frontier, handoff_queue);
      if (auto const handoff = collapse_frontier_for_transfer(frontier)) {
        remember_step(handoff->step_);
        plan_.steps_.at(handoff->step_)
          .images_after_.push_back(image_barrier_params{ .image_ = usage.image_,
            .range_ = usage.range_,
            .old_layout_ = state.layout_,
            .new_layout_ = next.layout_,
            .src_stage_ = source.stage_,
            .src_access_ = source.access_,
            .src_queue_family_ = state.family_,
            .dst_queue_family_ = family });
      }
      remember_step(step);
      plan_.steps_.at(step).images_before_.push_back(image_barrier_params{ .image_ = usage.image_,
        .range_ = usage.range_,
        .old_layout_ = state.layout_,
        .new_layout_ = next.layout_,
        .dst_stage_ = next.stage_,
        .dst_access_ = next.access_,
        .src_queue_family_ = state.family_,
        .dst_queue_family_ = family });
    } else {
      auto const source = source_scope(frontier, queue);
      remember_step(step);
      plan_.steps_.at(step).images_before_.push_back(image_barrier_params{ .image_ = usage.image_,
        .range_ = usage.range_,
        .old_layout_ = state.layout_,
        .new_layout_ = next.layout_,
        .src_stage_ = source.stage_,
        .dst_stage_ = next.stage_,
        .src_access_ = source.access_,
        .dst_access_ = next.access_ });
    }
    state.layout_ = after.layout_;
    state.family_ = family;
    frontier.anchor_ =
      tracked_image{ .access_ = usage.access_, .scope_ = after, .step_ = step, .family_ = family, .queue_ = queue };
    frontier.readers_.clear();
    if (usage.access_ == resource_access::read) { frontier.readers_.push_back(*frontier.anchor_); }
  }

  [[nodiscard]] auto
    use_image(image_use usage, std::size_t step, std::uint32_t family, VkQueue queue, bool render_pass_transition)
      -> status
  {
    if (usage.image_ == VK_NULL_HANDLE || step >= plan_.steps_.size()) {
      return fail(errc::invalid_argument, "invalid graph image use");
    }
    if (!valid(usage)) { return fail(errc::invalid_argument, "image usage and access are incompatible"); }
    VKEXEC_TRY_ASSIGN(region, normalize(usage.range_));
    usage_scope const next = image_scope(usage);
    usage_scope after = next;
    if (usage.final_layout_ != VK_IMAGE_LAYOUT_UNDEFINED) { after.layout_ = usage.final_layout_; }
    auto found = std::ranges::find_if(
      images_, [usage](tracked_image_resource const &entry) -> bool { return entry.image_ == usage.image_; });
    bool exclusive = true;
    if (found != images_.end()) {
      if (auto const extent = found->extent_) {
        exclusive = extent->sharing_mode_ == VK_SHARING_MODE_EXCLUSIVE;
        VKEXEC_TRY(clamp_image_region(region, *extent));
      }
      // A combined depth/stencil usage is an indivisible layout domain.
      // Mixing it with separate-aspect declarations needs device/format metadata.
      VKEXEC_TRY(reject_mixed_aspect_declarations(found->regions_, region));
    }
    std::vector<image_region_state> regions;
    if (found != images_.end()) {
      VKEXEC_TRY_ASSIGN(partitioned, partition_image_regions(found->regions_, region));
      regions = std::move(partitioned);
    } else {
      regions.push_back(image_region_state{ .region_ = region, .accesses_ = {} });
    }
    // Validate every piece, including uncovered subresources, before modifying the plan.
    VKEXEC_TRY(validate_image_use_conflicts(
      regions, region, usage, step, family, queue, exclusive, next, after, render_pass_transition));
    if (found != images_.end()) { remember_image(static_cast<std::size_t>(std::distance(images_.begin(), found))); }
    apply_image_region_uses(
      regions, region, usage, step, family, queue, exclusive, next, after, render_pass_transition);
    merge_image_regions(regions);
    if (found == images_.end()) {
      resource_allocation_fault::maybe_throw();
      images_.push_back(
        tracked_image_resource{ .image_ = usage.image_, .regions_ = std::move(regions), .extent_ = std::nullopt });
    } else {
      found->regions_ = std::move(regions);
    }
    plan_.image_uses_.push_back(resource_sync_plan::image_access{ .image_ = usage.image_,
      .usage_ = usage.usage_,
      .final_layout_ = usage.final_layout_,
      .step_ = step,
      .range_ = usage.range_ });
    return {};
  }

  auto advance_buffer_region(buffer_region_state &state,
    buffer_use usage,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue,
    bool transfer) -> void
  {
    usage.offset_ = state.range_.begin_;
    usage.size_ = region_size(state.range_);
    auto const next = buffer_scope(usage);
    auto &frontier = state.accesses_;
    if (!frontier.anchor_ && frontier.readers_.empty()) {
      auto const first_access =
        tracked_buffer{ .access_ = usage.access_, .scope_ = next, .step_ = step, .family_ = family, .queue_ = queue };
      state.family_ = family;
      if (usage.access_ == resource_access::read) {
        frontier.readers_.push_back(first_access);
      } else {
        frontier.anchor_ = first_access;
      }
      return;
    }
    if (usage.access_ == resource_access::read && !transfer) {
      if (frontier.anchor_) {
        auto const &anchor = *frontier.anchor_;
        add_dependency(anchor.step_, step);
        if (anchor.access_ != resource_access::read) {
          auto const source = source_scope(access_frontier<tracked_buffer>{ .anchor_ = anchor, .readers_ = {} }, queue);
          remember_step(step);
          plan_.steps_.at(step).buffers_before_.push_back(buffer_barrier_params{ .buffer_ = usage.buffer_,
            .offset_ = usage.offset_,
            .size_ = usage.size_,
            .src_stage_ = source.stage_,
            .dst_stage_ = next.stage_,
            .src_access_ = source.access_,
            .dst_access_ = next.access_ });
        }
      }
      auto const reader =
        tracked_buffer{ .access_ = usage.access_, .scope_ = next, .step_ = step, .family_ = family, .queue_ = queue };
      if (std::ranges::find(frontier.readers_, reader) == frontier.readers_.end()) {
        frontier.readers_.push_back(reader);
      }
      return;
    }
    depend_on_frontier(frontier, step);
    if (transfer) {
      auto *const handoff_queue = frontier_handoff_queue(frontier);
      auto const source = source_scope(frontier, handoff_queue);
      if (auto const handoff = collapse_frontier_for_transfer(frontier)) {
        remember_step(handoff->step_);
        plan_.steps_.at(handoff->step_)
          .buffers_after_.push_back(buffer_barrier_params{ .buffer_ = usage.buffer_,
            .offset_ = usage.offset_,
            .size_ = usage.size_,
            .src_stage_ = source.stage_,
            .src_access_ = source.access_,
            .src_queue_family_ = state.family_,
            .dst_queue_family_ = family });
      }
      remember_step(step);
      plan_.steps_.at(step).buffers_before_.push_back(buffer_barrier_params{ .buffer_ = usage.buffer_,
        .offset_ = usage.offset_,
        .size_ = usage.size_,
        .dst_stage_ = next.stage_,
        .dst_access_ = next.access_,
        .src_queue_family_ = state.family_,
        .dst_queue_family_ = family });
    } else {
      auto const source = source_scope(frontier, queue);
      remember_step(step);
      plan_.steps_.at(step).buffers_before_.push_back(buffer_barrier_params{ .buffer_ = usage.buffer_,
        .offset_ = usage.offset_,
        .size_ = usage.size_,
        .src_stage_ = source.stage_,
        .dst_stage_ = next.stage_,
        .src_access_ = source.access_,
        .dst_access_ = next.access_ });
    }
    state.family_ = family;
    frontier.anchor_ =
      tracked_buffer{ .access_ = usage.access_, .scope_ = next, .step_ = step, .family_ = family, .queue_ = queue };
    frontier.readers_.clear();
  }

public:
  explicit resource_state_tracker(std::size_t step_count) { plan_.steps_.resize(step_count); }

  [[nodiscard]] auto register_extent(buffer_extent extent) -> status
  {
    if (extent.buffer_ == VK_NULL_HANDLE || extent.size_ == 0
        || (extent.sharing_mode_ != VK_SHARING_MODE_EXCLUSIVE && extent.sharing_mode_ != VK_SHARING_MODE_CONCURRENT)) {
      return fail(errc::invalid_argument, "invalid graph buffer extent");
    }
    auto found = std::ranges::find_if(buffers_,
      [extent](tracked_buffer_resource const &resource) -> bool { return resource.buffer_ == extent.buffer_; });
    if (found == buffers_.end()) {
      resource_allocation_fault::maybe_throw();
      buffers_.push_back(tracked_buffer_resource{
        .buffer_ = extent.buffer_, .regions_ = {}, .size_ = extent.size_, .sharing_mode_ = extent.sharing_mode_ });
      return {};
    }
    if (found->size_ == extent.size_ && found->sharing_mode_ == extent.sharing_mode_) { return {}; }
    return fail(errc::invalid_argument, "buffer extent must be registered consistently before its first use");
  }

  [[nodiscard]] auto register_extent(image_extent extent) -> status
  {
    if (extent.image_ == VK_NULL_HANDLE || extent.mip_levels_ == 0 || extent.array_layers_ == 0
        || extent.mip_levels_ == VK_REMAINING_MIP_LEVELS || extent.array_layers_ == VK_REMAINING_ARRAY_LAYERS
        || (extent.sharing_mode_ != VK_SHARING_MODE_EXCLUSIVE && extent.sharing_mode_ != VK_SHARING_MODE_CONCURRENT)) {
      return fail(errc::invalid_argument, "invalid graph image extent");
    }
    auto found = std::ranges::find_if(
      images_, [extent](tracked_image_resource const &resource) -> bool { return resource.image_ == extent.image_; });
    if (found == images_.end()) {
      resource_allocation_fault::maybe_throw();
      images_.push_back(tracked_image_resource{ .image_ = extent.image_, .regions_ = {}, .extent_ = extent });
      return {};
    }
    if (found->extent_ && found->extent_->mip_levels_ == extent.mip_levels_
        && found->extent_->array_layers_ == extent.array_layers_
        && found->extent_->sharing_mode_ == extent.sharing_mode_) {
      return {};
    }
    return fail(errc::invalid_argument, "image extent must be registered consistently before its first use");
  }

  [[nodiscard]] auto use(image_use usage, std::size_t step, std::uint32_t family, VkQueue queue = VK_NULL_HANDLE)
    -> status
  { return use_image(usage, step, family, queue, false); }

  //! Synchronizes an attachment to the layout required at vkCmdBeginRenderPass.
  //! UNDEFINED leaves the layout transition to the render pass itself.
  [[nodiscard]] auto use_attachment(image_use usage,
    VkImageLayout render_pass_initial_layout,
    std::size_t step,
    std::uint32_t family,
    VkQueue queue = VK_NULL_HANDLE) -> status
  {
    if (render_pass_initial_layout != VK_IMAGE_LAYOUT_UNDEFINED) { usage.layout_ = render_pass_initial_layout; }
    return use_image(usage, step, family, queue, render_pass_initial_layout == VK_IMAGE_LAYOUT_UNDEFINED);
  }

  [[nodiscard]] auto use(buffer_use usage, std::size_t step, std::uint32_t family, VkQueue queue = VK_NULL_HANDLE)
    -> status
  {
    if (usage.buffer_ == VK_NULL_HANDLE || step >= plan_.steps_.size()) {
      return fail(errc::invalid_argument, "invalid graph buffer use");
    }
    if (!valid(usage)) { return fail(errc::invalid_argument, "buffer usage and access are incompatible"); }
    VKEXEC_TRY_ASSIGN(range, normalize(usage));
    auto found = std::ranges::find_if(
      buffers_, [usage](tracked_buffer_resource const &entry) -> bool { return entry.buffer_ == usage.buffer_; });
    bool created = false;
    if (found != buffers_.end()) {
      if (auto const size = found->size_) { VKEXEC_TRY(clamp_buffer_range(range, *size)); }
    } else {
      resource_allocation_fault::maybe_throw();
      buffers_.push_back(tracked_buffer_resource{ .buffer_ = usage.buffer_, .regions_ = {}, .size_ = std::nullopt });
      found = std::prev(buffers_.end());
      created = true;
    }
    // Validate every intersection before splitting or adding barriers and dependencies.
    VKEXEC_TRY(validate_buffer_use_conflicts(found->regions_, range, usage, step, family, queue));
    VKEXEC_TRY_ASSIGN(partitioned, partition_buffer_regions(found->regions_, range));
    if (!created) { remember_buffer(static_cast<std::size_t>(std::distance(buffers_.begin(), found))); }
    auto regions = std::move(partitioned);
    for (auto &region : regions) {
      if (overlaps(region.range_, range)) {
        advance_buffer_region(region,
          usage,
          step,
          family,
          queue,
          found->sharing_mode_ == VK_SHARING_MODE_EXCLUSIVE && region.family_ != family);
      }
    }
    merge_buffer_regions(regions);
    found->regions_ = std::move(regions);
    return {};
  }

  //! Applies every usage atomically: on any failure the tracker is left unchanged.
  template<class Uses>
  [[nodiscard]] auto
    use(Uses const &declarations, std::size_t step, std::uint32_t family, VkQueue queue = VK_NULL_HANDLE) -> status
  {
    batch_transaction_guard guard{ *this };
    if constexpr (requires { declarations.image_extents_; }) {
      for (auto const extent : declarations.image_extents_) {
        if (auto registered = register_extent(extent); !registered) {
          guard.rollback();
          return fail(registered);
        }
      }
    }
    if constexpr (requires { declarations.buffer_extents_; }) {
      for (auto const extent : declarations.buffer_extents_) {
        if (auto registered = register_extent(extent); !registered) {
          guard.rollback();
          return fail(registered);
        }
      }
    }
    for (image_use const usage : declarations.images_) {
      if (auto used = use(usage, step, family, queue); !used) {
        guard.rollback();
        return fail(used);
      }
    }
    for (buffer_use const usage : declarations.buffers_) {
      if (auto used = use(usage, step, family, queue); !used) {
        guard.rollback();
        return fail(used);
      }
    }
    guard.commit();
    return {};
  }

  [[nodiscard]] auto region_counts() const noexcept -> resource_region_counts
  {
    resource_region_counts counts{};
    for (auto const &resource : buffers_) { counts.buffers_ += resource.regions_.size(); }
    for (auto const &resource : images_) { counts.images_ += resource.regions_.size(); }
    return counts;
  }

  [[nodiscard]] auto finish() && -> resource_sync_plan
  {
    for (auto &step : plan_.steps_) {
      coalesce_barriers(step.buffers_before_);
      coalesce_barriers(step.buffers_after_);
      coalesce_barriers(step.images_before_);
      coalesce_barriers(step.images_after_);
    }
    return std::move(plan_);
  }
};
}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_HPP
