#ifndef VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_TRANSACTION_HPP
#define VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_TRANSACTION_HPP

#include <vkexec/detail/resource_state_tracker_validation.hpp>

namespace vkexec::detail {

//! Journals pre-existing mutated resources and barrier-vector append baselines.
//! Newly appended resources are discarded by restoring `buffer_count` / `image_count`.
struct resource_state_tracker_batch_transaction
{
  std::size_t buffer_count_{};
  std::size_t image_count_{};
  std::size_t dependency_count_{};
  std::size_t image_use_count_{};
  struct buffer_checkpoint
  {
    std::size_t index_{};
    tracked_buffer_resource prior_{};
  };
  struct image_checkpoint
  {
    std::size_t index_{};
    tracked_image_resource prior_{};
  };
  struct step_checkpoint
  {
    std::size_t step_{};
    std::size_t buffers_before_{};
    std::size_t buffers_after_{};
    std::size_t images_before_{};
    std::size_t images_after_{};
  };
  std::vector<buffer_checkpoint> buffers_;
  std::vector<image_checkpoint> images_;
  std::vector<step_checkpoint> steps_;
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_RESOURCE_STATE_TRACKER_TRANSACTION_HPP
