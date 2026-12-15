// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>

#include <vkexec/detail/move_only_function.hpp>
#include <vkexec/detail/worker_callbacks.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_context.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>

namespace {

struct nothrow_task
{
  auto operator()() noexcept -> void {}
};

struct throwing_task
{
  auto operator()() -> void {}
};

struct throwing_destructor_task
{
  throwing_destructor_task() = default;
  throwing_destructor_task(throwing_destructor_task const &) = default;
  auto operator=(throwing_destructor_task const &) -> throwing_destructor_task & = default;
  throwing_destructor_task(throwing_destructor_task &&) = default;
  auto operator=(throwing_destructor_task &&) -> throwing_destructor_task & = default;
  // Intentionally non-trivial: GCC 12 can treat a defaulted noexcept(false)
  // destructor as nothrow.
  // NOLINTNEXTLINE(hicpp-use-equals-default,modernize-use-equals-default)
  ~throwing_destructor_task() noexcept(false) {}
  auto operator()() noexcept -> void {}
};

struct throwing_move_task
{
  throwing_move_task() = default;
  throwing_move_task(throwing_move_task const &) = delete;
  auto operator=(throwing_move_task const &) -> throwing_move_task & = delete;
  // Intentionally non-trivial: keep the noexcept(false) move observable on
  // older compilers.
  // NOLINTNEXTLINE(hicpp-use-equals-default,modernize-use-equals-default)
  throwing_move_task([[maybe_unused]] throwing_move_task &&other) noexcept(false) {}
  auto operator=(throwing_move_task &&) -> throwing_move_task & = delete;
  ~throwing_move_task() noexcept = default;
  auto operator()() noexcept -> void {}
};

struct throwing_stop_token
{
  template<class Callback> using callback_type = stdexec::inplace_stop_callback<Callback>;

  bool requested_{ false };
  bool possible_{ true };

  [[nodiscard]] auto stop_requested() const -> bool { return requested_; }
  [[nodiscard]] auto stop_possible() const noexcept -> bool { return possible_; }

  friend auto operator==(throwing_stop_token const &, throwing_stop_token const &) -> bool = default;
};

struct nothrow_stop
{
  auto operator()() noexcept -> bool { return false; }
};

struct throwing_stop
{
  auto operator()() -> bool { return false; }
};

struct nothrow_done
{
  auto operator()(std::optional<vkexec::error> &&failure, bool /*stopped*/) noexcept -> void
  {
    auto consumed = std::move(failure);
    (void)consumed;
  }
};

struct throwing_done
{
  auto operator()(std::optional<vkexec::error> &&failure, bool /*stopped*/) -> void
  {
    auto consumed = std::move(failure);
    (void)consumed;
  }
};

struct throwing_destructor_done
{
  throwing_destructor_done() = default;
  throwing_destructor_done(throwing_destructor_done const &) = default;
  auto operator=(throwing_destructor_done const &) -> throwing_destructor_done & = default;
  throwing_destructor_done(throwing_destructor_done &&) = default;
  auto operator=(throwing_destructor_done &&) -> throwing_destructor_done & = default;
  // NOLINTNEXTLINE(hicpp-use-equals-default,modernize-use-equals-default)
  ~throwing_destructor_done() noexcept(false) {}
  auto operator()(std::optional<vkexec::error> &&failure, bool /*stopped*/) noexcept -> void
  {
    auto consumed = std::move(failure);
    (void)consumed;
  }
};

template<class Task>
concept host_enqueuable = requires(vkexec::queue_context &ctx, Task task) {
  ::vkexec::detail::context_access::enqueue_host(ctx, std::move(task));
};

template<class Token, class Done>
concept fence_enqueuable = requires(vkexec::queue_context &ctx, Token token, Done done) {
  ::vkexec::detail::context_access::enqueue_fence_wait(
    ctx, VK_NULL_HANDLE, VK_NULL_HANDLE, std::move(token), std::move(done));
  ::vkexec::detail::context_access::prepare_borrowed_fence_wait(ctx, vkexec::detail::stop_fn{}, std::move(done));
};

using task_fn = vkexec::detail::host_task_fn;
using stop_fn = vkexec::detail::stop_fn;
using done_fn = vkexec::detail::done_fn;
using value_fn = vkexec::detail::move_only_function<int()>;

static_assert(std::constructible_from<task_fn, nothrow_task>);
static_assert(!std::constructible_from<task_fn, throwing_task>);
static_assert(!std::is_nothrow_destructible_v<throwing_destructor_task>);
static_assert(!std::constructible_from<task_fn, throwing_destructor_task>);
static_assert(!std::constructible_from<value_fn, nothrow_task>);
static_assert(!std::is_nothrow_move_constructible_v<throwing_move_task>);
static_assert(std::constructible_from<task_fn, throwing_move_task>);
static_assert(noexcept(std::declval<task_fn &>()()));
static_assert(std::constructible_from<stop_fn, nothrow_stop>);
static_assert(!std::constructible_from<stop_fn, throwing_stop>);
static_assert(noexcept(std::declval<stop_fn &>()()));
static_assert(std::constructible_from<done_fn, nothrow_done>);
static_assert(!std::constructible_from<done_fn, throwing_done>);
static_assert(!std::constructible_from<done_fn, throwing_destructor_done>);
static_assert(noexcept(std::declval<done_fn &>()(std::declval<std::optional<vkexec::error> &&>(), false)));
static_assert(host_enqueuable<nothrow_task>);
static_assert(!host_enqueuable<throwing_task>);
static_assert(!host_enqueuable<throwing_destructor_task>);
static_assert(!stdexec::stoppable_token<throwing_stop_token>);
static_assert(throwing_stop_token{} == throwing_stop_token{});
static_assert(!fence_enqueuable<throwing_stop_token, nothrow_done>);
static_assert(stdexec::stoppable_token<stdexec::inplace_stop_token>);
static_assert(fence_enqueuable<stdexec::inplace_stop_token, nothrow_done>);
static_assert(!fence_enqueuable<stdexec::inplace_stop_token, throwing_done>);
static_assert(!fence_enqueuable<stdexec::inplace_stop_token, throwing_destructor_done>);

TEST_CASE("noexcept move-only callback moves and invokes", "[vkexec][callback]")
{
  int calls = 0;
  task_fn first{ [&calls]() noexcept -> void { ++calls; } };
  task_fn second{ std::move(first) };
  REQUIRE_FALSE(first);
  second();
  REQUIRE(calls == 1);
}

TEST_CASE("noexcept callback invokes heap-backed callable", "[vkexec][callback]")
{
  std::array<int, 32> values{};
  constexpr int expected = 42;
  values.front() = expected;
  int result = 0;
  task_fn callback{ [values, &result]() noexcept -> void { result = values.front(); } };
  callback();
  REQUIRE(result == expected);
}

TEST_CASE("noexcept callback stores a callable with a throwing move", "[vkexec][callback]")
{
  task_fn callback{ throwing_move_task{} };
  REQUIRE(callback);
  callback();
}

}// namespace

// NOLINTEND(readability-function-cognitive-complexity)
