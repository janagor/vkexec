#include "core/gpu_failure_test_support.hpp"
#include "test_helpers.hpp"
#include "vkexec/detail/test_vulkan_dispatch.hpp"

#include <vkexec/detail/config.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vkexec_wsi/wsi.hpp>

#include <catch2/catch_test_macros.hpp>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <vulkan/vk_platform.h>
#include <vulkan/vulkan_core.h>

#include <array>
#include <atomic>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <semaphore>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

namespace {

template<class Handle> auto fake_handle(std::uintptr_t handle_number) -> Handle
{
  if constexpr (std::is_pointer_v<Handle>) {
    // These synthetic handles are inspected only by the injected driver calls.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast,performance-no-int-to-ptr)
    return reinterpret_cast<Handle>(handle_number);
  } else {
    return static_cast<Handle>(handle_number);
  }
}

struct driver_probe
{
  VkSwapchainKHR swapchain_ = fake_handle<VkSwapchainKHR>(1);
  VkSemaphore available_ = fake_handle<VkSemaphore>(2);
  VkSemaphore rendered_ = fake_handle<VkSemaphore>(3);
  std::uint32_t image_index_ = 7;

  std::array<VkResult, 3> acquire_results_{ VK_SUCCESS, VK_SUCCESS, VK_SUCCESS };
  VkResult present_result_ = VK_SUCCESS;
  std::atomic<bool> retry_forever_{ false };
  bool hold_acquire_{};
  bool hold_present_{};
  std::atomic<bool> release_{ false };
  std::binary_semaphore entered_{ 0 };
  std::thread::id caller_ = std::this_thread::get_id();
  std::atomic<int> acquires_{ 0 };
  std::atomic<int> presents_{ 0 };
  std::array<std::chrono::steady_clock::time_point, 3> attempts_{};
  bool acquire_arguments_matched_{ false };
  bool present_arguments_matched_{ false };
};

// Tests install only one fake driver per process.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
driver_probe *probe{};

auto VKAPI_CALL acquire_image(VkDevice /*device*/,
  VkSwapchainKHR swapchain,
  std::uint64_t timeout,
  VkSemaphore semaphore,
  VkFence fence,
  std::uint32_t *index) -> VkResult
{
  auto &state = *probe;
  int const call = state.acquires_.fetch_add(1);
  if (std::cmp_less(call, state.attempts_.size())) {
    state.attempts_.at(static_cast<std::size_t>(call)) = std::chrono::steady_clock::now();
  }
  state.acquire_arguments_matched_ = swapchain == state.swapchain_ && timeout == 0 && semaphore == state.available_
                                     && fence == VK_NULL_HANDLE && std::this_thread::get_id() != state.caller_;
  if (call == 0 && (state.hold_acquire_ || state.retry_forever_.load())) {
    state.entered_.release();
    if (state.hold_acquire_) { state.release_.wait(false); }
  }
  if (state.retry_forever_.load()) { return VK_NOT_READY; }
  *index = state.image_index_;
  return state.acquire_results_.at(static_cast<std::size_t>(call));
}

auto VKAPI_CALL present_image(VkQueue /*queue*/, VkPresentInfoKHR const *info) -> VkResult
{
  auto &state = *probe;
  state.presents_.fetch_add(1);
  state.present_arguments_matched_ = info->swapchainCount == 1 && *info->pSwapchains == state.swapchain_
                                     && *info->pImageIndices == state.image_index_ && info->waitSemaphoreCount == 1
                                     && *info->pWaitSemaphores == state.rendered_
                                     && std::this_thread::get_id() != state.caller_;
  if (state.hold_present_) {
    state.entered_.release();
    state.release_.wait(false);
  }
  return state.present_result_;
}

auto mock_dispatch(driver_probe &state) -> vkexec::detail::test_vulkan_dispatch
{
  probe = &state;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.acquire_next_image_ = acquire_image;
  dispatch.queue_present_ = present_image;
  return dispatch;
}

auto VKAPI_CALL reject_recording(VkQueue /*queue*/,
  std::uint32_t /*count*/,
  VkSubmitInfo2 const * /*submissions*/,
  VkFence /*fence*/) -> VkResult
{ return VK_ERROR_OUT_OF_DEVICE_MEMORY; }

template<class Value> struct receiver
{
  using receiver_concept = stdexec::receiver_t;

  terminal_counts *counts_{};
  Value *value_{};
  stdexec::inplace_stop_token token_;

  auto set_value(Value value) && noexcept -> void
  {
    *value_ = value;
    counts_->signal(counts_->values_);
  }

  auto set_error(vkexec::error const &err) && noexcept -> void
  {
    counts_->error_code_.store(err.code_.value());
    counts_->signal(counts_->errors_);
  }

#if VKEXEC_HAS_EXCEPTIONS
  auto set_error(std::exception_ptr exception) && noexcept -> void
  {
    counts_->exception_ = std::move(exception);
    counts_->signal(counts_->errors_);
  }
#endif

  auto set_stopped() && noexcept -> void { counts_->signal(counts_->stopped_); }

  [[nodiscard]] auto get_env() const noexcept -> auto { return stdexec::prop{ stdexec::get_stop_token, token_ }; }
};

using acquire_sender =
  decltype(vkexec::wsi::acquire_next_image(std::declval<vkexec::scheduler>(), VK_NULL_HANDLE, VK_NULL_HANDLE));
using present_sender = decltype(vkexec::wsi::present(std::declval<vkexec::scheduler>(), VK_NULL_HANDLE, 0, {}));
static_assert(stdexec::sender<acquire_sender>);
static_assert(stdexec::sender<present_sender>);
// NOLINTNEXTLINE(misc-include-cleaner) -- supplied by public stdexec/execution.hpp
static_assert(stdexec::sends_stopped<acquire_sender>);
// NOLINTNEXTLINE(misc-include-cleaner) -- supplied by public stdexec/execution.hpp
static_assert(!stdexec::sends_stopped<present_sender>);

}// namespace

TEST_CASE("WSI acquire connects lazily and retries at a bounded cadence", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  state.acquire_results_ = { VK_NOT_READY, VK_TIMEOUT, VK_SUBOPTIMAL_KHR };
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  auto sender = vkexec::wsi::acquire_next_image(ctx->get_scheduler(), state.swapchain_, state.available_);
  terminal_counts counts;
  vkexec::wsi::acquired_image acquired;
  auto operation = stdexec::connect(sender, receiver{ .counts_ = &counts, .value_ = &acquired, .token_ = {} });
  CHECK(state.acquires_.load() == 0);
  stdexec::start(operation);
  REQUIRE(counts.wait());
  CHECK(counts.exactly_one());
  CHECK(counts.values_.load() == 1);
  CHECK(acquired.status == VK_SUBOPTIMAL_KHR);
  CHECK(acquired.image_index == state.image_index_);
  CHECK(state.acquire_arguments_matched_);
  CHECK(state.acquires_.load() == 3);
  CHECK(state.attempts_.at(1) - state.attempts_.at(0) >= std::chrono::milliseconds{ 1 });
  CHECK(state.attempts_.at(2) - state.attempts_.at(1) >= std::chrono::milliseconds{ 1 });
}

TEST_CASE("a pending WSI acquire lets recording proceed and stops between attempts", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  state.retry_forever_ = true;
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts counts;
  vkexec::wsi::acquired_image acquired;
  stdexec::inplace_stop_source source;
  auto operation =
    stdexec::connect(vkexec::wsi::acquire_next_image(ctx->get_scheduler(), state.swapchain_, state.available_),
      receiver{ .counts_ = &counts, .value_ = &acquired, .token_ = source.get_token() });
  stdexec::start(operation);
  bool const attempted = state.entered_.try_acquire_for(completion_timeout);
  auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer /*cmd*/) noexcept -> void {});
  bool const recorded = stdexec::sync_wait(work).has_value();
  source.request_stop();
  REQUIRE(counts.wait());
  CHECK(attempted);
  CHECK(recorded);
  CHECK(counts.exactly_one());
  CHECK(counts.stopped_.load() == 1);
}

TEST_CASE("WSI acquire preserves success racing with stop", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  state.hold_acquire_ = true;
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  terminal_counts counts;
  vkexec::wsi::acquired_image acquired;
  stdexec::inplace_stop_source source;
  auto operation =
    stdexec::connect(vkexec::wsi::acquire_next_image(ctx->get_scheduler(), state.swapchain_, state.available_),
      receiver{ .counts_ = &counts, .value_ = &acquired, .token_ = source.get_token() });
  bool const stop_before_start = GENERATE(true, false);
  if (stop_before_start) { source.request_stop(); }
  stdexec::start(operation);
  bool const attempted = !stop_before_start && state.entered_.try_acquire_for(completion_timeout);
  source.request_stop();
  state.release_.store(true);
  state.release_.notify_all();
  REQUIRE(counts.wait());
  CHECK(counts.exactly_one());
  if (stop_before_start) {
    CHECK(state.acquires_.load() == 0);
    CHECK(counts.stopped_.load() == 1);
  } else {
    CHECK(attempted);
    CHECK(state.acquire_arguments_matched_);
    CHECK(counts.values_.load() == 1);
    CHECK(acquired.image_index == state.image_index_);
    CHECK(acquired.status == VK_SUCCESS);
  }
}

TEST_CASE("WSI acquire forwards exact terminal errors without retry", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  auto const error =
    GENERATE(VK_ERROR_OUT_OF_DATE_KHR, VK_ERROR_SURFACE_LOST_KHR, VK_ERROR_DEVICE_LOST, VK_ERROR_OUT_OF_HOST_MEMORY);
  state.acquire_results_.front() = error;
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  auto work = vkexec::wsi::acquire_next_image(ctx->get_scheduler(), state.swapchain_, state.available_)
              | stdexec::then([](vkexec::wsi::acquired_image) -> std::error_code { return {}; })
              | stdexec::upon_error([](auto const &failure) -> std::error_code {
                  if constexpr (std::is_same_v<std::decay_t<decltype(failure)>, vkexec::error>) {
                    return failure.code_;
                  } else {
                    return std::make_error_code(std::errc::not_enough_memory);
                  }
                });
  auto const result = stdexec::sync_wait(work);
  REQUIRE(result);
  CHECK(std::get<0>(*result) == vkexec::make_vk_error_code(error));
  CHECK(state.acquires_.load() == 1);
}

TEST_CASE("WSI present is lazy, owns its waits and serializes the queue call", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  state.hold_present_ = true;
  state.present_result_ = VK_SUBOPTIMAL_KHR;
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  auto const sender = [&]() -> auto {
    std::array const waits{ state.rendered_ };
    return vkexec::wsi::present(ctx->get_scheduler(), state.swapchain_, state.image_index_, waits);
  }();
  terminal_counts counts;
  VkResult status = VK_NOT_READY;
  stdexec::inplace_stop_source source;
  source.request_stop();
  auto operation =
    stdexec::connect(sender, receiver{ .counts_ = &counts, .value_ = &status, .token_ = source.get_token() });
  CHECK(state.presents_.load() == 0);
  stdexec::start(operation);
  bool const entered = state.entered_.try_acquire_for(completion_timeout);
  std::binary_semaphore locked{ 0 };
  std::binary_semaphore locking{ 0 };
  std::jthread const direct_queue_access([&]() -> void {
    locking.release();
    auto const lock = ctx->lock_queue();
    locked.release();
  });
  locking.acquire();
  bool const overlapped = locked.try_acquire_for(std::chrono::milliseconds{ 30 });
  bool const completed_early = counts.exactly_one();
  state.release_.store(true);
  state.release_.notify_all();
  REQUIRE(counts.wait());
  CHECK(entered);
  CHECK_FALSE(overlapped);
  CHECK_FALSE(completed_early);
  CHECK(counts.exactly_one());
  CHECK(counts.values_.load() == 1);
  CHECK(status == VK_SUBOPTIMAL_KHR);
  CHECK(state.present_arguments_matched_);
}

TEST_CASE("WSI present reports return status and unlocks before completion", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  state.present_result_ = GENERATE(VK_SUCCESS,
    VK_ERROR_OUT_OF_DATE_KHR,
    VK_ERROR_SURFACE_LOST_KHR,
    VK_ERROR_OUT_OF_DEVICE_MEMORY,
    VK_ERROR_DEVICE_LOST);
  auto dispatch = mock_dispatch(state);
  dispatch_reset const installed{ dispatch, *ctx };
  std::array const waits{ state.rendered_ };
  auto work = vkexec::wsi::present(ctx->get_scheduler(), state.swapchain_, state.image_index_, waits)
              | stdexec::then([&](VkResult status) -> int {
                  auto const lock = ctx->lock_queue();
                  return static_cast<int>(status);
                })
              | stdexec::upon_error([&](auto const &failure) -> int {
                  auto const lock = ctx->lock_queue();
                  if constexpr (std::is_same_v<std::decay_t<decltype(failure)>, vkexec::error>) {
                    return failure.code_.value();
                  } else {
                    return VK_ERROR_UNKNOWN;
                  }
                });
  auto const result = stdexec::sync_wait(work);
  REQUIRE(result);
  CHECK(std::get<0>(*result) == state.present_result_);
  CHECK(state.presents_.load() == 1);
  CHECK(state.present_arguments_matched_);
}

TEST_CASE("a failed render leaves the WSI acquisition obligation visible", "[vkexec][wsi]")
{
  auto ctx = vkexec::test::require_context();
  driver_probe state;
  auto dispatch = mock_dispatch(state);
  dispatch.queue_submit_ = reject_recording;
  dispatch_reset const installed{ dispatch, *ctx };
  std::optional<vkexec::wsi::acquired_image> obligation;
  auto const scheduler = ctx->get_scheduler();
  auto work = vkexec::wsi::acquire_next_image(scheduler, state.swapchain_, state.available_)
              | stdexec::let_value([&](vkexec::wsi::acquired_image acquired) -> auto {
                  obligation = acquired;
                  return stdexec::schedule(scheduler) | vkexec::record([](VkCommandBuffer /*cmd*/) noexcept -> void {})
                         | stdexec::let_value([&state, scheduler, acquired]() -> auto {
                             return vkexec::wsi::present(scheduler, state.swapchain_, acquired.image_index, {});
                           });
                })
              | stdexec::then([](VkResult) -> std::error_code { return {}; })
              | stdexec::upon_error([](auto const &failure) -> std::error_code {
                  if constexpr (std::is_same_v<std::decay_t<decltype(failure)>, vkexec::error>) {
                    return failure.code_;
                  } else {
                    return std::make_error_code(std::errc::not_enough_memory);
                  }
                });
  auto const result = stdexec::sync_wait(work);
  REQUIRE(result);
  REQUIRE(obligation);
  CHECK(obligation->image_index == state.image_index_);
  CHECK(obligation->status == VK_SUCCESS);
  CHECK(std::get<0>(*result) == vkexec::make_vk_error_code(VK_ERROR_OUT_OF_DEVICE_MEMORY));
  CHECK(state.acquires_.load() == 1);
  CHECK(state.presents_.load() == 0);
}
