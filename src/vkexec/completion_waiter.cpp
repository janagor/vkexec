#include "detail/completion_waiter.hpp"
#include "detail/retirement_wait.hpp"
#include "detail/test_vulkan_dispatch.hpp"

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#if VKEXEC_HAS_EXCEPTIONS
#include <vkexec/detail/error_helpers.hpp>
#endif

#include <vulkan/vulkan_core.h>

#include <atomic>
#include <cstdint>
#if !VKEXEC_HAS_EXCEPTIONS || defined(VKEXEC_TEST_VULKAN_DISPATCH)
#include <exception>
#endif
#include <mutex>
#include <optional>
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
#include <new>
#endif
#include <utility>

namespace vkexec::detail {
namespace {

  constexpr std::uint64_t poll_timeout_ns = 1'000'000ULL;

}// namespace

completion_waiter::completion_waiter(VkDevice device) : device_(device)
{
  VkSemaphoreTypeCreateInfo const type{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
    .pNext = nullptr,
    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    .initialValue = 0 };
  VkSemaphoreCreateInfo const create{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type, .flags = 0 };
  if (VkResult const result = vkCreateSemaphore(device_, &create, nullptr, &timeline_); result != VK_SUCCESS) {
#if VKEXEC_HAS_EXCEPTIONS
    // The queue_context constructor documents throwing the Vulkan error value.
    // NOLINTNEXTLINE(hicpp-exception-baseclass)
    throw make_vk_error(result, "vkCreateSemaphore for queue completion failed");
#else
    std::terminate();
#endif
  }
#if VKEXEC_HAS_EXCEPTIONS
  try {
#endif
    thread_ = std::thread([this]() noexcept -> void { run(); });
#if VKEXEC_HAS_EXCEPTIONS
  } catch (...) {
    vkDestroySemaphore(device_, timeline_, nullptr);
    throw;
  }
#endif
}

completion_waiter::~completion_waiter()
{
  shutdown();
  vkDestroySemaphore(device_, timeline_, nullptr);
}

auto completion_waiter::arm(pending_submission &prepared, std::uint64_t value) noexcept -> void
{
  prepared.front().value_ = value;
  {
    std::scoped_lock const lock(mutex_);
    pending_.splice(pending_.end(), prepared);
  }
  cv_.notify_one();
}

auto completion_waiter::shutdown() -> void
{
  {
    std::scoped_lock const lock(mutex_);
    if (shutting_down_) { return; }
    shutting_down_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) { thread_.join(); }
}

auto completion_waiter::wait_next() noexcept -> void
{
  auto const value = active_.front().value_;
  VkSemaphoreWaitInfo const wait{ .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    .pNext = nullptr,
    .flags = 0,
    .semaphoreCount = 1,
    .pSemaphores = &timeline_,
    .pValues = &value };

  std::optional<completion_error> failure;
  bool const known_loss = lost();
  VkResult waited{};
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  try {
    if (auto dispatch = current_test_vulkan_dispatch(); dispatch && dispatch->device_ == device_
                                                        && dispatch->fail_completion_poll_ != nullptr
                                                        && dispatch->fail_completion_poll_()) {
      throw std::bad_alloc{};
    }
#endif
    waited = dispatch_wait_semaphores(device_, &wait, poll_timeout_ns);
    if (waited == VK_TIMEOUT) { return; }
    if (waited != VK_SUCCESS) { failure = make_vk_error_code(waited); }
#if VKEXEC_HAS_EXCEPTIONS && defined(VKEXEC_TEST_VULKAN_DISPATCH)
  } catch (...) {
    failure = std::current_exception();
  }
#endif

  if (waited == VK_ERROR_DEVICE_LOST) { mark_lost(); }
  if (failure) {
    // Fault tests can report loss before the real device finishes. An
    // uninstrumented wait also establishes retirement after other wait errors.
    // Vulkan requires this wait to return even when loss prevents the signal.
    if (wait_for_retirement(device_, wait) == VK_ERROR_DEVICE_LOST) { mark_lost(); }
  }
  if (known_loss || (!failure && lost())) { failure = make_vk_error_code(VK_ERROR_DEVICE_LOST); }
  retired_.store(value, std::memory_order_relaxed);
  auto done = std::move(active_.front().on_done_);
  active_.pop_front();
  done(std::move(failure));
}

auto completion_waiter::run() -> void
{
  while (true) {
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this]() -> bool { return shutting_down_ || !pending_.empty() || !active_.empty(); });
      active_.splice(active_.end(), pending_);
      if (shutting_down_ && active_.empty()) { return; }
    }
    wait_next();
  }
}

}// namespace vkexec::detail
