#ifndef VKEXEC_TEST_SCHEDULER_TEST_SUPPORT_HPP
#define VKEXEC_TEST_SCHEDULER_TEST_SUPPORT_HPP

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/domain.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vkexec/scheduler.hpp>

#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#if VKEXEC_HAS_EXCEPTIONS
#include <exception>
#include <stdexcept>
#endif
#include <future>
#include <memory>
#include <optional>
#include <semaphore>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

inline namespace vkexec_scheduler_test_support {

struct empty_receiver_env
{
};

inline auto signal_promise(std::promise<void> &promise) noexcept -> void
{
#if VKEXEC_HAS_EXCEPTIONS
  try {
    promise.set_value();
  } catch (std::future_error const &err) {
    (void)err;// already satisfied
  }
#else
  promise.set_value();
#endif
}

struct completion_probe_receiver
{
  using receiver_concept = stdexec::receiver_t;

  std::promise<void> *completed_{ nullptr };

  auto signal_done() const noexcept -> void { signal_promise(*completed_); }

  auto set_value() const && noexcept -> void { signal_done(); }

  auto set_error(vkexec::error const & /*err*/) const && noexcept -> void { signal_done(); }

#if VKEXEC_HAS_EXCEPTIONS
  auto set_error(std::exception_ptr const & /*exception*/) const && noexcept -> void { signal_done(); }
#endif

  auto set_stopped() const && noexcept -> void { signal_done(); }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] auto get_env() const noexcept -> empty_receiver_env { return {}; }
};

struct schedule_outcome_receiver
{
  using receiver_concept = stdexec::receiver_t;

  std::atomic<int> *outcome_{ nullptr };
  std::binary_semaphore *completed_{ nullptr };

  auto complete(int value) const noexcept -> void
  {
    // NOLINTNEXTLINE(misc-const-correctness)
    int expected = 0;
    if (!outcome_->compare_exchange_strong(expected, value)) { std::terminate(); }
    completed_->release();
  }

  auto set_value() const && noexcept -> void { complete(1); }
  auto set_error(vkexec::error const & /*err*/) const && noexcept -> void { complete(2); }
#if VKEXEC_HAS_EXCEPTIONS
  auto set_error(std::exception_ptr const & /*exception*/) const && noexcept -> void { complete(2); }
#endif
  auto set_stopped() const && noexcept -> void { complete(3); }

  // cppcheck-suppress functionStatic
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] auto get_env() const noexcept -> empty_receiver_env { return {}; }
};

struct move_only_recorder_probe
{
  std::unique_ptr<int> state_;

  // A non-const lvalue callable, as required by record().
  auto operator()(VkCommandBuffer /*cmd*/) & -> void { state_.reset(); }
};

struct release_flag
{
  std::atomic_bool *gate_{ nullptr };

  explicit release_flag(std::atomic_bool &value) noexcept : gate_(&value) {}

  release_flag(release_flag const &) = delete;
  auto operator=(release_flag const &) -> release_flag & = delete;
  release_flag(release_flag &&) = delete;
  auto operator=(release_flag &&) -> release_flag & = delete;

  auto release() noexcept -> void
  {
    if (gate_ == nullptr) { return; }
    gate_->store(true, std::memory_order_release);
    gate_->notify_all();
    gate_ = nullptr;
  }

  ~release_flag() noexcept { release(); }
};

}// namespace vkexec_scheduler_test_support

template<class Sender, class CompletionTag>
concept advertises_completion_scheduler =
  requires(Sender const &sndr) { stdexec::get_completion_scheduler<CompletionTag>(stdexec::get_env(sndr)); };

using move_only_graph_t =
  vkexec::detail::pass_sequence_sender<vkexec::detail::native_record_step<move_only_recorder_probe>>;

template<class Graph>
concept rvalue_connectable_graph = requires(Graph graph, completion_probe_receiver receiver) {
  stdexec::connect(std::move(graph), std::move(receiver));
};

template<class Graph>
concept const_lvalue_connectable_graph =
  requires(Graph const &graph, completion_probe_receiver receiver) { stdexec::connect(graph, std::move(receiver)); };

template<class Sender, class Closure>
concept pipeable_with =
  requires(Sender &&sender, Closure &&closure) { std::forward<Sender>(sender) | std::forward<Closure>(closure); };

using move_only_closure_t = decltype(vkexec::record(std::declval<move_only_recorder_probe>()));

static_assert(std::move_constructible<move_only_graph_t>);
static_assert(!std::copy_constructible<move_only_graph_t>);
static_assert(rvalue_connectable_graph<move_only_graph_t>);
static_assert(!const_lvalue_connectable_graph<move_only_graph_t>);
static_assert(pipeable_with<decltype(stdexec::schedule(std::declval<vkexec::scheduler>())), move_only_closure_t>);
static_assert(!pipeable_with<decltype(stdexec::schedule(std::declval<vkexec::scheduler>())), move_only_closure_t &>);
static_assert(advertises_completion_scheduler<decltype(stdexec::schedule(std::declval<vkexec::scheduler>())),
  stdexec::set_value_t>);
static_assert(!advertises_completion_scheduler<decltype(stdexec::schedule(std::declval<vkexec::scheduler>())),
  stdexec::set_error_t>);
static_assert(!advertises_completion_scheduler<decltype(stdexec::schedule(std::declval<vkexec::scheduler>())),
  stdexec::set_stopped_t>);
using expected_completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(),
  stdexec::set_error_t(vkexec::error),
#if VKEXEC_HAS_EXCEPTIONS
  stdexec::set_error_t(std::exception_ptr),
#endif
  stdexec::set_stopped_t()>;

static_assert(std::same_as<decltype(stdexec::schedule(std::declval<vkexec::scheduler>()))::completion_signatures,
  expected_completion_signatures>);
static_assert(
  std::same_as<vkexec::detail::pass_sequence_sender<>::completion_signatures, expected_completion_signatures>);

static_assert(noexcept(
  std::declval<vkexec::detail::pass_sequence_sender<> const &>().connect(std::declval<completion_probe_receiver>())));

static_assert(advertises_completion_scheduler<vkexec::detail::pass_sequence_sender<>, stdexec::set_value_t>);
static_assert(!advertises_completion_scheduler<vkexec::detail::pass_sequence_sender<>, stdexec::set_error_t>);


static_assert(vkexec::detail::vkexec_predecessor<decltype(stdexec::schedule(std::declval<vkexec::scheduler>()))>);
static_assert(vkexec::detail::vkexec_predecessor<vkexec::detail::pass_sequence_sender<>>);

#endif// VKEXEC_TEST_SCHEDULER_TEST_SUPPORT_HPP
