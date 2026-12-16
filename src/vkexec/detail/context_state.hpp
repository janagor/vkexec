#ifndef VKEXEC_DETAIL_CONTEXT_STATE_HPP
#define VKEXEC_DETAIL_CONTEXT_STATE_HPP

#include "completion_waiter.hpp"
#include "host_agent.hpp"

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <mutex>
#include <vector>

namespace vkexec::detail {

struct context_state
{
  context_state(VkDevice device, VkQueue queue, std::uint32_t family)
    : device_(device), queue_(queue), family_(family), completion_waiter_(device)
  {}

  ~context_state();
  context_state(context_state const &) = delete;
  auto operator=(context_state const &) -> context_state & = delete;
  context_state(context_state &&) = delete;
  auto operator=(context_state &&) -> context_state & = delete;

  VkDevice device_;
  VkQueue queue_;
  std::uint32_t family_;
  mutable std::mutex queue_mutex_;
  std::uint64_t last_submission_{};
  // A checked-out pool has exactly one host owner.
  std::mutex command_pools_mutex_;
  std::vector<VkCommandPool> available_command_pools_;
  completion_waiter completion_waiter_;
  host_agent host_agent_;
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_CONTEXT_STATE_HPP
