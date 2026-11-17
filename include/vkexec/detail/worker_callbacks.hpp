#ifndef VKEXEC_DETAIL_WORKER_CALLBACKS_HPP
#define VKEXEC_DETAIL_WORKER_CALLBACKS_HPP

//! \file
//! Non-throwing callbacks dispatched by the context worker agents.

#include <vkexec/detail/move_only_function.hpp>
#include <vkexec/error.hpp>

#include <vulkan/vulkan_core.h>

#include <optional>
#include <type_traits>

namespace vkexec::detail {

// Prepared before submission; arm transfers a preallocated job to the fence agent.
// Destroying an unarmed registration cancels it without invoking the callback.
// Retain the context until completion; arm must be called exactly once with a submitted fence.
struct prepared_fence_wait
{
  prepared_fence_wait() = default;
  prepared_fence_wait(prepared_fence_wait const &) = delete;
  auto operator=(prepared_fence_wait const &) -> prepared_fence_wait & = delete;
  prepared_fence_wait(prepared_fence_wait &&) = delete;
  auto operator=(prepared_fence_wait &&) -> prepared_fence_wait & = delete;
  virtual ~prepared_fence_wait() = default;
  auto arm(VkFence fence) noexcept -> void { arm(fence, {}); }
  virtual auto arm(VkFence fence, std::optional<error> failure) noexcept -> void = 0;
};

using host_task_fn = move_only_function<void() noexcept>;
using stop_fn = move_only_function<bool() noexcept>;
using done_fn = move_only_function<void(std::optional<error> &&, bool) noexcept>;

static_assert(std::is_nothrow_move_constructible_v<host_task_fn>);
static_assert(std::is_nothrow_move_constructible_v<stop_fn>);
static_assert(std::is_nothrow_move_constructible_v<done_fn>);
static_assert(std::is_nothrow_destructible_v<host_task_fn>);
static_assert(std::is_nothrow_destructible_v<stop_fn>);
static_assert(std::is_nothrow_destructible_v<done_fn>);
static_assert(std::is_nothrow_move_constructible_v<std::optional<error>>);

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_WORKER_CALLBACKS_HPP
