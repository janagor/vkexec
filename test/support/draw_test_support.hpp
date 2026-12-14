#ifndef VKEXEC_TEST_DRAW_TEST_SUPPORT_HPP
#define VKEXEC_TEST_DRAW_TEST_SUPPORT_HPP

// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <catch2/catch_test_macros.hpp>

#include "../../examples/triangle_shaders.hpp"
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sync_wait.hpp>
#include <vkexec_graphics/draw.hpp>
#include <vkexec_graphics/draw_basic.hpp>
#include <vkexec_graphics/draw_layers.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/present.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_vma/graphics.hpp>

#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
#include "vkexec/detail/test_vulkan_dispatch.hpp"
#endif

namespace vkexec::test::draw {

constexpr std::uint32_t presenter_width = 64;
constexpr std::uint32_t presenter_height = 64;
constexpr std::uint32_t triangle_vertices = 3;
constexpr int frame_slots = 2;
constexpr auto draw_timeout = std::chrono::seconds(5);
constexpr int post_stop_frames = 4;
constexpr int repeated_aborts = 8;
constexpr std::uint32_t single_subresource = 1;

[[nodiscard]] inline auto make_window_presenter() -> vkexec::owned::presenter
{
  struct window_system
  {
    bool initialized_{ glfwInit() == GLFW_TRUE };
    window_system() = default;
    window_system(window_system const &) = delete;
    auto operator=(window_system const &) -> window_system & = delete;
    window_system(window_system &&) = delete;
    auto operator=(window_system &&) -> window_system & = delete;
    ~window_system()
    {
      if (initialized_) { glfwTerminate(); }
    }
  };
  static window_system const runtime;
  if (!runtime.initialized_) { SKIP("GLFW display unavailable"); }
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  // Keep the native window on the starter thread even when a receiver releases
  // its presenter on the fence worker. Static destruction precedes glfwTerminate.
  static auto native_window = std::shared_ptr<GLFWwindow>(
    glfwCreateWindow(presenter_width, presenter_height, "vkexec presentation tests", nullptr, nullptr),
    glfwDestroyWindow);
  auto window = native_window;
  if (!window) { SKIP("GLFW window unavailable"); }
  std::uint32_t extension_count = 0;
  auto *extensions = glfwGetRequiredInstanceExtensions(&extension_count);
  if (extensions == nullptr || extension_count == 0) { SKIP("GLFW Vulkan surface unavailable"); }
  auto outcome = vkexec::try_sync_wait_value(vkexec::factory::make_presenter({
    .width_ = presenter_width,
    .height_ = presenter_height,
    .validation_layers_ = false,
    .surface_instance_extensions_ = [&]() -> std::vector<char const *> {
      std::span const required{ extensions, extension_count };
      return { required.begin(), required.end() };
    }(),
    .create_surface_ = [window](VkInstance instance) -> vkexec::result<VkSurfaceKHR> {
      VkSurfaceKHR surface = VK_NULL_HANDLE;
      auto result = glfwCreateWindowSurface(instance, window.get(), nullptr, &surface);
      if (result != VK_SUCCESS) { return vkexec::fail(result, "glfwCreateWindowSurface failed"); }
      return surface;
    },
    .create_depth_attachment_ = vkexec::vma::make_depth_attachment_factory(),
    .requirements_ = {},
  }));
  if (!outcome) { vkexec::test::skip_if_no_vulkan(outcome.error()); }
  return vkexec::expected_take(outcome);
}

[[nodiscard]] inline auto make_triangle_pipeline(vkexec::owned::presenter &win) -> vkexec::owned::graphics_pipeline
{
  return vkexec::test::sync_wait_value(vkexec::factory::make_graphics_pipeline(
    win.ctx(), win.render_pass(), vkexec::shaders::triangle_vert, vkexec::shaders::triangle_frag));
}

struct presentation_fixture
{
  vkexec::owned::presenter win_;
  vkexec::owned::graphics_pipeline pipeline_;

  presentation_fixture() : win_(make_window_presenter()), pipeline_(make_triangle_pipeline(win_)) {}

  [[nodiscard]] auto draw_sender() -> auto
  { return stdexec::schedule(win_.ctx().get_scheduler()) | vkexec::draw(win_, pipeline_, triangle_vertices); }
};

struct draw_receiver_env
{
};

[[noreturn]] inline auto fail_draw_test_timeout(char const *phase) noexcept -> void
{
  (void)std::fputs("Draw regression timed out during ", stderr);
  (void)std::fputs(phase, stderr);
  (void)std::fputs("; exiting without unwinding live GPU resources.\n", stderr);
  (void)std::fflush(stderr);
  std::_Exit(EXIT_FAILURE);
}

struct draw_completion_guard
{
  std::future<bool> *future_;
  explicit draw_completion_guard(std::future<bool> &future) noexcept : future_(&future) {}
  draw_completion_guard(draw_completion_guard const &) = delete;
  auto operator=(draw_completion_guard const &) -> draw_completion_guard & = delete;
  draw_completion_guard(draw_completion_guard &&) = delete;
  auto operator=(draw_completion_guard &&) -> draw_completion_guard & = delete;
  ~draw_completion_guard()
  {
    // A failed deadline assertion must neither destroy a live receiver nor wait
    // indefinitely during unwinding. CTest also bounds the whole test process.
    if (future_->valid() && future_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      fail_draw_test_timeout("completion");
    }
  }
};

struct draw_error_receiver
{
  using receiver_concept = stdexec::receiver_t;
  std::promise<bool> *done_;
  [[nodiscard]] static auto get_env() noexcept -> draw_receiver_env { return {}; }
  auto set_value() const && noexcept -> void { done_->set_value(false); }
  template<class Error> auto set_error(Error const & /*error*/) && noexcept -> void { done_->set_value(true); }
  auto set_stopped() const && noexcept -> void { done_->set_value(false); }
};

struct draw_owner_release_state
{
  std::binary_semaphore entered_{ 0 };
  std::binary_semaphore release_{ 0 };
  std::function<void()> release_owners_;
  std::promise<bool> completed_;
  std::thread::id starter_thread_;
  std::thread::id completion_thread_;
};

struct draw_owner_release_receiver
{
  using receiver_concept = stdexec::receiver_t;
  std::shared_ptr<draw_owner_release_state> state_;
  [[nodiscard]] static auto get_env() noexcept -> draw_receiver_env { return {}; }
  auto set_value() && noexcept -> void { std::move(*this).finish(true); }
  template<class Error> auto set_error(Error const & /*error*/) && noexcept -> void { std::move(*this).finish(false); }
  auto set_stopped() && noexcept -> void { std::move(*this).finish(false); }

  auto finish(bool success) && noexcept -> void
  {
    // Keep the probe alive independently of the operation we are about to delete.
    auto state = std::move(state_);
    state->completion_thread_ = std::this_thread::get_id();
    state->entered_.release();
    if (state->completion_thread_ != state->starter_thread_) {
      // Ensure start() and its temporary context facade have returned before
      // dropping the last operation/presenter runtime owners on the fence worker.
      if (!state->release_.try_acquire_for(draw_timeout)) { fail_draw_test_timeout("completion release gate"); }
    }
    state->release_owners_();
    state->completed_.set_value(success);
  }
};

#ifdef VKEXEC_TEST_VULKAN_DISPATCH
inline std::atomic<bool> fail_draw_submit{ false };
inline std::atomic<bool> fail_draw_present{ false };
inline std::atomic<bool> fail_draw_finish{ false };

inline auto VKAPI_CALL draw_submit_fault(VkQueue queue, std::uint32_t count, VkSubmitInfo const *info, VkFence fence)
  -> VkResult
{
  if (count != 0 && fail_draw_submit.exchange(false)) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
  return vkQueueSubmit(queue, count, info, fence);
}

inline auto VKAPI_CALL draw_present_fault(VkQueue queue, VkPresentInfoKHR const *info) -> VkResult
{
  if (fail_draw_present.exchange(false)) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
  return vkQueuePresentKHR(queue, info);
}

inline auto VKAPI_CALL draw_finish_fault(VkCommandBuffer cmd) -> VkResult
{
  if (fail_draw_finish.exchange(false)) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
  return vkEndCommandBuffer(cmd);
}

// Delay the real fence worker after Vulkan confirms retirement, before it can
// reap the first draw. The presenter still runs on the test's starter thread.
struct draw_submission_snapshot
{
  std::array<VkFence, 4> fences_{};
  std::size_t count_{};
};

struct draw_slot_delay
{
  std::binary_semaphore entered_{ 0 };
  std::binary_semaphore release_{ 0 };
  std::atomic<bool> pause_once_{ true };
  std::atomic<VkFence> first_{ VK_NULL_HANDLE };

  auto record_submission(VkFence fence) noexcept -> void
  {
    {
      std::scoped_lock lock(submission_mutex_);
      if (submissions_.count_ >= submissions_.fences_.size()) { std::terminate(); }
      submissions_.fences_[submissions_.count_++] = fence;
      if (submissions_.count_ == 1) { first_.store(fence, std::memory_order_release); }
    }
    submission_changed_.notify_all();
  }

  auto wait_for_submissions(std::size_t count) -> std::optional<draw_submission_snapshot>
  {
    std::unique_lock lock(submission_mutex_);
    if (!submission_changed_.wait_for(
          lock, draw_timeout, [&]() noexcept -> bool { return submissions_.count_ >= count; })) {
      return std::nullopt;
    }
    return submissions_;
  }

private:
  std::mutex submission_mutex_;
  std::condition_variable submission_changed_;
  draw_submission_snapshot submissions_;
};
inline std::atomic<draw_slot_delay *> active_draw_slot_delay{ nullptr };

struct draw_slot_delay_scope
{
  explicit draw_slot_delay_scope(draw_slot_delay &delay) { active_draw_slot_delay = &delay; }
  ~draw_slot_delay_scope() { active_draw_slot_delay = nullptr; }
  draw_slot_delay_scope(draw_slot_delay_scope const &) = delete;
  auto operator=(draw_slot_delay_scope const &) -> draw_slot_delay_scope & = delete;
};

inline auto record_draw_slot_submit(VkFence fence) noexcept -> void
{
  auto *delay = active_draw_slot_delay.load();
  if (!delay) { std::terminate(); }
  delay->record_submission(fence);
}

inline auto VKAPI_CALL draw_slot_submit(VkQueue queue, std::uint32_t count, VkSubmitInfo const *info, VkFence fence)
  -> VkResult
{
  auto const result = vkQueueSubmit(queue, count, info, fence);
  // Empty scheduler markers precede a draw through continues_on.
  if (result == VK_SUCCESS && count != 0) { record_draw_slot_submit(fence); }
  return result;
}

inline auto VKAPI_CALL
  draw_slot_wait(VkDevice device, std::uint32_t count, VkFence const *fences, VkBool32 wait_all, std::uint64_t timeout)
    -> VkResult
{
  auto const result = vkWaitForFences(device, count, fences, wait_all, timeout);
  if (auto *delay = active_draw_slot_delay.load();
    delay && result == VK_SUCCESS && wait_all == VK_FALSE && delay->pause_once_.load()) {
    auto const first = delay->first_.load(std::memory_order_acquire);
    if (first != VK_NULL_HANDLE && vkGetFenceStatus(device, first) == VK_SUCCESS
        && delay->pause_once_.exchange(false)) {
      delay->entered_.release();
      if (!delay->release_.try_acquire_for(draw_timeout)) { fail_draw_test_timeout("delayed fence worker"); }
    }
  }
  return result;
}

struct draw_slot_outcome
{
  std::atomic<int> terminals_{};
  std::atomic<int> values_{};
  std::promise<bool> completed_;
};

struct draw_slot_receiver
{
  using receiver_concept = stdexec::receiver_t;
  std::shared_ptr<draw_slot_outcome> outcome_;
  std::function<void()> continuation_{};
  auto get_env() const noexcept -> draw_receiver_env { return {}; }
  auto set_value() && noexcept -> void { std::move(*this).finish(true); }
  template<class Error> auto set_error(Error const & /*error*/) && noexcept -> void { std::move(*this).finish(false); }
  auto set_stopped() && noexcept -> void { std::move(*this).finish(false); }
  auto finish(bool success) && noexcept -> void
  {
    auto outcome = std::move(outcome_);
    auto continuation = std::move(continuation_);
    if (outcome->terminals_.fetch_add(1) != 0) { std::terminate(); }
    if (success) { ++outcome->values_; }
    if (continuation) { continuation(); }
    outcome->completed_.set_value(success);
  }
};

struct draw_dispatch_install
{
  draw_dispatch_install(vkexec::detail::test_vulkan_dispatch dispatch, vkexec::context &ctx)
  {
    dispatch.device_ = ctx.device();
    dispatch.queues_ = { ctx.compute_queue(), ctx.graphics_queue(), ctx.present_queue() };
    vkexec::detail::set_test_vulkan_dispatch(&dispatch);
  }
  ~draw_dispatch_install() { vkexec::detail::set_test_vulkan_dispatch(nullptr); }
  draw_dispatch_install(draw_dispatch_install const &) = delete;
  auto operator=(draw_dispatch_install const &) -> draw_dispatch_install & = delete;
};
#endif

}// namespace vkexec::test::draw

// NOLINTEND(readability-function-cognitive-complexity)

#endif// VKEXEC_TEST_DRAW_TEST_SUPPORT_HPP
