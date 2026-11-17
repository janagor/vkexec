// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/config.hpp>
#include <vkexec/error.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sender.hpp>
#include <vkexec/sync_wait.hpp>
#include <vkexec/sync_wait_outcome.hpp>

#include <stdexec/execution.hpp>

#include <concepts>
#include <memory>
#include <optional>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

#if !VKEXEC_HAS_EXCEPTIONS && defined(__unix__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if VKEXEC_HAS_EXCEPTIONS
#include <stdexcept>
#include <vkexec/detail/normalize_errors.hpp>
#endif

#ifdef VKEXEC_EXPECT_NO_EXCEPTIONS
static_assert(VKEXEC_HAS_EXCEPTIONS == 0);
#endif

namespace {

constexpr auto expected_value = 42;
constexpr auto sync_wait_pair_integer = 1;
constexpr auto sync_wait_pair_floating_point = 2.0;
#if !VKEXEC_HAS_EXCEPTIONS && defined(__unix__)
constexpr auto terminate_exit_code = 86;
#endif

struct status_factory
{
  auto operator()() const -> vkexec::status { return {}; }
};

struct empty_factory
{
  auto operator()() const -> vkexec::result<int> { return expected_value; }
};

struct move_only_factory
{
  std::unique_ptr<int> value_;

  explicit move_only_factory(std::unique_ptr<int> initial_value) : value_(std::move(initial_value)) {}
  ~move_only_factory() = default;
  move_only_factory(move_only_factory &&) = default;
  move_only_factory(move_only_factory const &) = delete;
  auto operator=(move_only_factory &&) -> move_only_factory & = default;
  auto operator=(move_only_factory const &) -> move_only_factory & = delete;

  auto operator()() const -> vkexec::result<int> { return *value_; }
};

struct copyable_factory
{
  int value_{ expected_value };
  auto operator()() const -> vkexec::result<int> { return value_; }
};

struct move_construct_only
{
  int value_{};

  move_construct_only() = default;
  explicit move_construct_only(int initial_value) : value_(initial_value) {}
  ~move_construct_only() = default;

  move_construct_only(move_construct_only &&) = default;
  move_construct_only(move_construct_only const &) = delete;

  auto operator=(move_construct_only &&) -> move_construct_only & = delete;
  auto operator=(move_construct_only const &) -> move_construct_only & = delete;
};

struct reference_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(int &)>;
};

struct const_reference_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(int const &)>;
};

struct multiple_value_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(int), stdexec::set_value_t(double)>;
};

struct no_value_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_error_t(vkexec::error)>;
};

}// namespace

template<class Sender>
concept sync_wait_value_tuple_well_formed = requires { typename vkexec::detail::sync_wait_value_tuple_t<Sender>; };

static_assert(stdexec::sender<vkexec::detail::factory_sender<empty_factory>>);
static_assert(stdexec::sender<vkexec::detail::factory_sender<status_factory>>);

static_assert(std::same_as<vkexec::detail::factory_sender<empty_factory>::completion_signatures,
  stdexec::
    completion_signatures<stdexec::set_value_t(int), stdexec::set_error_t(vkexec::error), stdexec::set_stopped_t()>>);

static_assert(std::same_as<vkexec::detail::factory_sender<status_factory>::completion_signatures,
  stdexec::
    completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(vkexec::error), stdexec::set_stopped_t()>>);

static_assert(std::move_constructible<vkexec::detail::factory_sender<move_only_factory>>);
static_assert(!std::copy_constructible<vkexec::detail::factory_sender<move_only_factory>>);
static_assert(stdexec::sender<vkexec::detail::factory_sender<move_only_factory>>);
static_assert(std::copy_constructible<vkexec::detail::factory_sender<copyable_factory>>);
static_assert(std::move_constructible<move_construct_only>);
static_assert(!std::is_move_assignable_v<move_construct_only>);

using sync_wait_empty_sender = decltype(stdexec::just());
using sync_wait_int_sender = decltype(stdexec::just(expected_value));
using sync_wait_pair_sender = decltype(stdexec::just(sync_wait_pair_integer, sync_wait_pair_floating_point));

static_assert(std::same_as<vkexec::detail::sync_wait_value_tuple_t<sync_wait_empty_sender>, std::tuple<>>);
static_assert(std::same_as<vkexec::detail::sync_wait_value_tuple_t<sync_wait_int_sender>, std::tuple<int>>);
static_assert(std::same_as<vkexec::detail::sync_wait_value_tuple_t<sync_wait_pair_sender>, std::tuple<int, double>>);
static_assert(std::same_as<vkexec::detail::sync_wait_value_tuple_t<reference_sender>, std::tuple<int>>);
static_assert(std::same_as<vkexec::detail::sync_wait_value_tuple_t<const_reference_sender>, std::tuple<int>>);
static_assert(stdexec::sender_in<sync_wait_int_sender, vkexec::detail::sync_wait_env>);
static_assert(stdexec::sender_to<sync_wait_int_sender, vkexec::detail::sync_wait_receiver_t<sync_wait_int_sender>>);
static_assert(!sync_wait_value_tuple_well_formed<multiple_value_sender>);
static_assert(!sync_wait_value_tuple_well_formed<no_value_sender>);
static_assert(
  std::same_as<decltype(vkexec::sync_wait(std::declval<sync_wait_int_sender>())), std::optional<std::tuple<int>>>);
static_assert(
  std::same_as<decltype(vkexec::try_sync_wait(std::declval<sync_wait_int_sender>())), vkexec::sync_wait_outcome<int>>);

TEST_CASE("sync_wait returns values with a stable return type", "[vkexec][sender]")
{
  auto values = vkexec::sync_wait(stdexec::just(expected_value));
  REQUIRE(values.has_value());
  REQUIRE(std::get<0>(*values) == expected_value);
}

TEST_CASE("factory_sender preserves concrete callable type", "[vkexec][sender]")
{
  auto lambda = []() -> vkexec::result<int> { return expected_value; };
  auto sndr = ::vkexec::detail::defer_result(lambda);

  STATIC_REQUIRE(std::same_as<decltype(sndr), vkexec::detail::factory_sender<decltype(lambda)>>);
  REQUIRE(vkexec::try_sync_wait_value(sndr).has_value());
}

TEST_CASE("factory_sender completes with a value", "[vkexec][sender]")
{
  auto outcome =
    vkexec::try_sync_wait_value(::vkexec::detail::defer_result([]() -> vkexec::result<int> { return expected_value; }));
  REQUIRE(outcome.has_value());
  REQUIRE(vkexec::expected_take(outcome) == expected_value);
}

TEST_CASE("factory_sender completes with an error", "[vkexec][sender]")
{
  auto outcome = vkexec::try_sync_wait(
    ::vkexec::detail::defer_result([]() -> vkexec::result<int> { return vkexec::fail(vkexec::errc::unsupported); }));
  REQUIRE(outcome.failed());
  REQUIRE(outcome.take_error().code_ == vkexec::make_error_code(vkexec::errc::unsupported));
}

TEST_CASE("factory_sender status completes successfully", "[vkexec][sender]")
{
  auto outcome = vkexec::try_sync_wait(::vkexec::detail::defer_result([]() -> vkexec::status { return {}; }));
  REQUIRE(outcome.has_value());
}

TEST_CASE("factory_sender status completes with an error", "[vkexec][sender]")
{
  auto outcome = vkexec::try_sync_wait(
    ::vkexec::detail::defer_result([]() -> vkexec::status { return vkexec::fail(vkexec::errc::invalid_argument); }));
  REQUIRE(outcome.failed());
  REQUIRE(outcome.take_error().code_ == vkexec::make_error_code(vkexec::errc::invalid_argument));
}

TEST_CASE("factory_sender respects pre-requested stop", "[vkexec][sender]")
{
  bool invoked = false;
  stdexec::inplace_stop_source source;
  source.request_stop();

  auto stopped_sndr = stdexec::write_env(::vkexec::detail::defer_result([&invoked]() -> vkexec::result<int> {
    invoked = true;
    return expected_value;
  }),
    stdexec::prop{ stdexec::get_stop_token, source.get_token() });

  auto const waited = vkexec::test::sync_wait_sender(std::move(stopped_sndr));
  REQUIRE_FALSE(invoked);
  REQUIRE(vkexec::test::sync_wait_stopped(waited));
}

TEST_CASE("factory_sender supports move-only factories", "[vkexec][sender]")
{
  auto ptr = std::make_unique<int>(expected_value);
  auto sndr = ::vkexec::detail::defer_result([ptr = std::move(ptr)]() mutable -> vkexec::result<int> { return *ptr; });

  auto outcome = vkexec::try_sync_wait_value(std::move(sndr));
  REQUIRE(outcome.has_value());
  REQUIRE(vkexec::expected_take(outcome) == expected_value);
}

TEST_CASE("factory_sender does not require move-assignable values", "[vkexec][sender]")
{
  auto sndr = ::vkexec::detail::defer_result(
    []() -> vkexec::result<move_construct_only> { return move_construct_only{ expected_value }; });

  auto outcome = vkexec::try_sync_wait_value(sndr);
  REQUIRE(outcome.has_value());
  REQUIRE(vkexec::expected_take(outcome).value_ == expected_value);
}

TEST_CASE("factory_sender copyable factory supports lvalue connect", "[vkexec][sender]")
{
  auto sndr = ::vkexec::detail::defer_result(copyable_factory{});
  auto outcome = vkexec::try_sync_wait_value(sndr);
  REQUIRE(outcome.has_value());
  REQUIRE(vkexec::expected_take(outcome) == expected_value);

  auto again = vkexec::try_sync_wait_value(sndr);
  REQUIRE(again.has_value());
  REQUIRE(vkexec::expected_take(again) == expected_value);
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("sync_wait converts sender errors to system_error", "[vkexec][sender]")
{
  auto sndr = ::vkexec::detail::defer_result(
    []() -> vkexec::result<int> { return vkexec::fail(vkexec::errc::unsupported, "unsupported test operation"); });
  REQUIRE_THROWS_AS(vkexec::sync_wait(sndr), std::system_error);
}
#elif defined(__unix__)
TEST_CASE("sync_wait terminates on sender error without exceptions", "[vkexec][sender]")
{
  auto const child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    std::set_terminate([]() -> void { _exit(terminate_exit_code); });
    auto sndr =
      ::vkexec::detail::defer_result([]() -> vkexec::result<int> { return vkexec::fail(vkexec::errc::unsupported); });
    (void)vkexec::sync_wait(sndr);
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  // NOLINTNEXTLINE(misc-include-cleaner) -- WIFEXITED is provided by sys/wait.h.
  REQUIRE(WIFEXITED(status));
  // NOLINTNEXTLINE(misc-include-cleaner) -- WEXITSTATUS is provided by sys/wait.h.
  REQUIRE(WEXITSTATUS(status) == terminate_exit_code);
}
#endif

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("normalized sender maps stdexec exceptions to vkexec error", "[vkexec][sender]")
{
  auto composed = stdexec::just(1) | stdexec::then([](int /*value*/) -> int { throw std::runtime_error("boom"); });
  auto outcome = vkexec::try_sync_wait(vkexec::detail::normalize_errors(composed));
  REQUIRE(outcome.failed());
  REQUIRE(outcome.take_error().code_ == vkexec::unexpected_exception_error().code_);
}

TEST_CASE("factory_sender maps factory exceptions to set_error", "[vkexec][sender]")
{
  auto outcome = vkexec::try_sync_wait(
    ::vkexec::detail::defer_result([]() -> vkexec::result<int> { throw std::runtime_error("boom"); }));
  REQUIRE(outcome.failed());
  REQUIRE(outcome.take_error().code_ == vkexec::unexpected_exception_error().code_);
}
#endif

// NOLINTEND(readability-function-cognitive-complexity)

TEST_CASE("standard wait supports move-only factory values", "[vkexec][sender]")
{
  auto outcome = stdexec::sync_wait(vkexec::detail::defer_result(
    []() -> vkexec::result<std::unique_ptr<int>> { return std::make_unique<int>(expected_value); }));
  REQUIRE(outcome.has_value());
  REQUIRE(*std::get<0>(*outcome) == expected_value);
}

TEST_CASE("standard wait distinguishes stopped completion", "[vkexec][sender]")
{
  stdexec::inplace_stop_source stop;
  stop.request_stop();
  bool invoked = false;
  auto sender = stdexec::write_env(vkexec::detail::defer_result([&]() -> vkexec::result<int> {
    invoked = true;
    return expected_value;
  }),
    stdexec::prop{ stdexec::get_stop_token, stop.get_token() });
  auto const outcome = stdexec::sync_wait(std::move(sender));
  REQUIRE_FALSE(outcome.has_value());
  REQUIRE_FALSE(invoked);
}

TEST_CASE("outcome wait retains typed errors in every exception mode", "[vkexec][sender]")
{
  auto outcome = vkexec::wait_outcome(vkexec::detail::defer_result(
    []() -> vkexec::result<int> { return vkexec::fail(vkexec::errc::unsupported, "typed error"); }));
  REQUIRE(outcome.failed());
  REQUIRE_FALSE(outcome.stopped_);
  REQUIRE(outcome.error_->code_ == vkexec::make_error_code(vkexec::errc::unsupported));
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("standard wait throws the original vkexec error type", "[vkexec][sender]")
{
  auto sender =
    vkexec::detail::defer_result([]() -> vkexec::result<int> { return vkexec::fail(vkexec::errc::unsupported); });
  REQUIRE_THROWS_AS(stdexec::sync_wait(sender), vkexec::error);
}
#endif
