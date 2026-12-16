#ifndef VKEXEC_DETAIL_WORKER_CALLBACKS_HPP
#define VKEXEC_DETAIL_WORKER_CALLBACKS_HPP

//! \file
//! Non-throwing callbacks dispatched by the context worker agents.

#include <vkexec/detail/move_only_function.hpp>

#include <vulkan/vulkan_core.h>

#include <exception>
#include <optional>
#include <span>
#include <system_error>
#include <type_traits>
#include <variant>

namespace vkexec::detail {

// Keep the worker callback ABI independent of the consumer's exception mode.
using completion_error = std::variant<std::error_code, std::exception_ptr>;

using host_task_fn = move_only_function<void() noexcept>;
using stop_fn = move_only_function<bool() noexcept>;
using done_fn = move_only_function<void(std::optional<completion_error> &&) noexcept>;

struct submission_sync
{
  std::span<VkSemaphoreSubmitInfo const> waits_;
  std::span<VkSemaphoreSubmitInfo const> signals_;
};

static_assert(std::is_nothrow_move_constructible_v<host_task_fn>);
static_assert(std::is_nothrow_move_constructible_v<stop_fn>);
static_assert(std::is_nothrow_move_constructible_v<done_fn>);
static_assert(std::is_nothrow_destructible_v<host_task_fn>);
static_assert(std::is_nothrow_destructible_v<stop_fn>);
static_assert(std::is_nothrow_destructible_v<done_fn>);
static_assert(std::is_nothrow_move_constructible_v<std::optional<completion_error>>);

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_WORKER_CALLBACKS_HPP
