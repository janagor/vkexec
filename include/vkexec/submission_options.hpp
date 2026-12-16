#ifndef VKEXEC_SUBMISSION_OPTIONS_HPP
#define VKEXEC_SUBMISSION_OPTIONS_HPP

//! \file
//! External semaphore dependencies for a recording submission.

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <span>

namespace vkexec {

// Keep the semaphore descriptor and options spelling of the public record API.
// NOLINTBEGIN(readability-identifier-naming)

//! One caller-owned binary or timeline semaphore. Use value zero for a binary semaphore.
struct semaphore_op
{
  VkSemaphore semaphore;
  std::uint64_t value;
  VkPipelineStageFlags2 stage_mask;
};

//! Explicit waits and signals for the first record of a batch.
//! record() copies the entries. Vulkan semaphore ownership stays with the caller.
struct submission_options
{
  // NOLINTNEXTLINE(readability-redundant-member-init) -- support designated initialization
  std::span<semaphore_op const> waits{};
  // NOLINTNEXTLINE(readability-redundant-member-init) -- support designated initialization
  std::span<semaphore_op const> signals{};
};

// NOLINTEND(readability-identifier-naming)

}// namespace vkexec

#endif// VKEXEC_SUBMISSION_OPTIONS_HPP
