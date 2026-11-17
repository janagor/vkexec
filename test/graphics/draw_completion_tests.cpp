#include "vkexec/config.hpp"
#include "vkexec/detail/worker_callbacks.hpp"
#include "vkexec/error.hpp"
#include "vkexec/result.hpp"
#include "vkexec/scheduler.hpp"
#include "vkexec_graphics/draw_basic.hpp"
#include "vkexec_graphics/draw_layers.hpp"
#include "vkexec_graphics/presenter.hpp"
#include <catch2/catch_test_macros.hpp>
#include <vkexec/sync_wait.hpp>
#include <vkexec_graphics/draw.hpp>

#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>

#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vulkan/vulkan_core.h>

// The controlled backend never calls Vulkan; give its opaque fence a real typed object.
struct VkFence_T
{
};

namespace {
constexpr int predecessor_value = 42;

template<class Child> struct draw_dependency
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = stdexec::completion_signatures<stdexec::set_value_t(),
    stdexec::set_error_t(vkexec::error),
    stdexec::set_error_t(std::exception_ptr),
    stdexec::set_stopped_t()>;
  Child child_;
  [[nodiscard]] auto get_env() const noexcept -> vkexec::scheduler_env { return {}; }
  template<class Receiver> auto connect(Receiver receiver) &&
  { return stdexec::connect(std::move(child_), std::move(receiver)); }
};

struct controlled_backend
{
  int acquisitions_{};
  int recordings_{};
  int submissions_{};
  int aborts_{};
  bool frame_open_{};
  bool invalidated_{};
  bool fail_abort_{};
  bool success_without_fence_{};
  bool no_frame_{};
  bool fail_prepare_{};
  bool fail_acquire_{};
  bool fail_submit_{};
  bool fail_present_{};
  bool ready_{};
  bool throw_prepare_{};
  bool throw_present_{};
  bool throw_record_{};
  bool armed_{};
  bool retired_{};
  stdexec::inplace_stop_source *stop_during_prepare_{};
  vkexec::detail::stop_fn stop_;
  vkexec::detail::done_fn done_;
  std::optional<vkexec::error> failure_;

  static auto failure() -> vkexec::error
  { return vkexec::make_error(vkexec::errc::invalid_argument, "controlled failure"); }

  auto retire(std::optional<vkexec::error> failure = {}) -> void
  {
    REQUIRE(armed_);
    REQUIRE_FALSE(retired_);
    retired_ = true;
    auto done = std::move(done_);
    if (failure_) { failure = std::move(failure_); }
    done(std::move(failure), stop_ && stop_());
  }

  struct registration final : vkexec::detail::prepared_fence_wait
  {
    controlled_backend *backend_{};
    vkexec::detail::stop_fn stop_;
    vkexec::detail::done_fn done_;

    registration(controlled_backend &backend, vkexec::detail::stop_fn stop, vkexec::detail::done_fn done)
      : backend_(&backend), stop_(std::move(stop)), done_(std::move(done))
    {}

    auto arm(VkFence /*fence*/, std::optional<vkexec::error> failure) noexcept -> void override
    {
      backend_->armed_ = true;
      backend_->stop_ = std::move(stop_);
      backend_->done_ = std::move(done_);
      backend_->failure_ = std::move(failure);
      if (backend_->ready_) { backend_->retire(); }
    }
  };

  template<class Token, class Done>
  auto prepare(Token token, Done done) -> vkexec::result<std::unique_ptr<vkexec::detail::prepared_fence_wait>>
  {
#if VKEXEC_HAS_EXCEPTIONS
    if (throw_prepare_) { throw std::bad_alloc{}; }
#endif
    if (fail_prepare_) { return vkexec::fail(failure()); }
    if (stop_during_prepare_) { stop_during_prepare_->request_stop(); }
    return std::unique_ptr<vkexec::detail::prepared_fence_wait>{ new registration(
      *this, [token]() noexcept -> bool { return token.stop_requested(); }, std::move(done)) };
  }

  auto begin() -> vkexec::result<std::optional<vkexec::frame>>
  {
    ++acquisitions_;
    if (frame_open_ || fail_acquire_) { return vkexec::fail(failure()); }
    if (invalidated_) { return std::optional<vkexec::frame>{}; }
    if (no_frame_) { return std::optional<vkexec::frame>{}; }
    frame_open_ = true;
    return std::optional{ vkexec::frame{} };
  }

  auto submit(vkexec::frame const & /*frame*/, VkFence &submitted) -> vkexec::status
  {
    if (fail_submit_) { return vkexec::fail(failure()); }
    if (success_without_fence_) { return {}; }
    ++submissions_;
    // Vulkan non-dispatchable handles can be pointer or integer types.
    submitted = fake_fence<VkFence>();
#if VKEXEC_HAS_EXCEPTIONS
    if (throw_present_) { throw std::bad_alloc{}; }
#endif
    if (fail_present_) { return vkexec::fail(failure()); }
    frame_open_ = false;
    return {};
  }

  auto abort(vkexec::frame const & /*frame*/, VkFence &submitted) -> vkexec::status
  {
    ++aborts_;
    if (fail_abort_) { return vkexec::fail(failure()); }
    submitted = fake_fence<VkFence>();
    frame_open_ = false;
    return {};
  }

  auto invalidate(vkexec::frame const & /*frame*/) noexcept -> void
  {
    frame_open_ = false;
    invalidated_ = true;
  }

  auto retirement_recovery() noexcept
  {
    return [this](vkexec::frame const &drawn) noexcept -> void { invalidate(drawn); };
  }

  template<class Fence> static auto fake_fence() -> Fence
  {
    if constexpr (std::is_pointer_v<Fence>) {
      static std::remove_pointer_t<Fence> storage;
      return &storage;
    } else {
      return Fence{ 1 };
    }
  }
};

struct outcomes
{
  int values_{};
  int errors_{};
  int stops_{};
  std::function<void()> terminal_;
  [[nodiscard]] auto total() const -> int { return values_ + errors_ + stops_; }
};

struct stop_env
{
  stdexec::inplace_stop_token token_;
  [[nodiscard]] auto query(stdexec::get_stop_token_t /*tag*/) const noexcept -> stdexec::inplace_stop_token
  { return token_; }
};

struct receiver
{
  using receiver_concept = stdexec::receiver_t;
  outcomes *out_{};
  stdexec::inplace_stop_token token_;
  [[nodiscard]] auto get_env() const noexcept -> stop_env { return { token_ }; }
  auto set_value() const && noexcept -> void
  {
    ++out_->values_;
    finish();
  }
  auto set_error(vkexec::error const & /*error*/) const && noexcept -> void
  {
    ++out_->errors_;
    finish();
  }
  auto set_error(std::exception_ptr const & /*exception*/) const && noexcept -> void
  {
    ++out_->errors_;
    finish();
  }
  auto set_stopped() const && noexcept -> void
  {
    ++out_->stops_;
    finish();
  }
  auto finish() const noexcept -> void
  {
    // The callback may destroy this receiver and its operation state.
    auto terminal = std::move(out_->terminal_);
    if (terminal) { terminal(); }
  }
};

struct controlled_sender
{
  using sender_concept = stdexec::sender_t;
  using completion_signatures = vkexec::draw_sender::completion_signatures;
  // stdexec introspects the first field as an algorithm tag. Keep it copyable.
  struct tag
  {
  };
  tag tag_{};
  controlled_backend *backend_{};
  std::shared_ptr<int> resource_;
  explicit controlled_sender(controlled_backend &backend, std::shared_ptr<int> resource = {})
    : backend_(&backend), resource_(std::move(resource))
  {}
  [[nodiscard]] static auto get_env() noexcept -> vkexec::detail::domain_env { return {}; }

  template<class Receiver> struct operation
  {
    controlled_backend *backend_{};
    Receiver receiver_;
    std::shared_ptr<int> resource_;
    auto start() noexcept -> void
    {
      vkexec::detail::start_draw_async_impl(
        true,
        *backend_,
        [this](vkexec::frame & /*frame*/) -> void {
#if VKEXEC_HAS_EXCEPTIONS
          if (backend_->throw_record_) { throw std::bad_alloc{}; }
#endif
          ++backend_->recordings_;
        },
        receiver_);
    }
  };

  template<class Receiver> [[nodiscard]] auto connect(Receiver rcvr) const -> operation<Receiver>
  { return { .backend_ = backend_, .receiver_ = std::move(rcvr), .resource_ = resource_ }; }
};

}// namespace

TEST_CASE("draw lifecycle is lazy and completes only after controlled retirement", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  outcomes out;
  controlled_sender sender{ backend };
  auto connected = stdexec::connect(sender, receiver{ .out_ = &out, .token_ = {} });
  REQUIRE(backend.acquisitions_ == 0);
  REQUIRE(backend.submissions_ == 0);
  stdexec::start(connected);
  REQUIRE(backend.submissions_ == 1);
  REQUIRE(backend.recordings_ == 1);
  REQUIRE(backend.armed_);
  REQUIRE_FALSE(backend.retired_);
  REQUIRE(out.total() == 0);
  backend.retire();
  REQUIRE(out.values_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw lifecycle propagates failures exactly once", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  SECTION("registration") { backend.fail_prepare_ = true; }
  SECTION("acquisition") { backend.fail_acquire_ = true; }
  SECTION("submission") { backend.fail_submit_ = true; }
  SECTION("presentation after submission") { backend.fail_present_ = true; }
  SECTION("fence wait") {}
#if VKEXEC_HAS_EXCEPTIONS
  SECTION("recording throws") { backend.throw_record_ = true; }
  SECTION("registration allocation throws") { backend.throw_prepare_ = true; }
  SECTION("presentation throws after submission") { backend.throw_present_ = true; }
#endif
  outcomes out;
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = {} });
  stdexec::start(connected);
  if (backend.armed_) {
    REQUIRE(out.total() == 0);
    if (backend.fail_present_ || backend.throw_present_) {
      backend.retire();
    } else {
      backend.retire(controlled_backend::failure());
    }
  } else {
    REQUIRE(backend.submissions_ == 0);
  }
  REQUIRE(out.errors_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw cancellation before acquisition submits no GPU work", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  outcomes out;
  stdexec::inplace_stop_source stop;
  SECTION("already requested") { stop.request_stop(); }
  SECTION("requested during wait preparation") { backend.stop_during_prepare_ = &stop; }
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = stop.get_token() });
  stdexec::start(connected);
  REQUIRE(backend.acquisitions_ == 0);
  REQUIRE(backend.submissions_ == 0);
  REQUIRE(out.stops_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw cancellation after submission defers completion until retirement", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  outcomes out;
  stdexec::inplace_stop_source stop;
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = stop.get_token() });
  stdexec::start(connected);
  stop.request_stop();
  REQUIRE(out.total() == 0);
  REQUIRE_FALSE(backend.retired_);
  backend.retire();
  REQUIRE(out.stops_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw no-frame and already-retired paths complete exactly once", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  SECTION("no frame") { backend.no_frame_ = true; }
  SECTION("already retired") { backend.ready_ = true; }
  outcomes out;
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = {} });
  stdexec::start(connected);
  REQUIRE(out.values_ == 1);
  REQUIRE(out.total() == 1);
  REQUIRE(backend.submissions_ == (backend.no_frame_ ? 0 : 1));
}

TEST_CASE("draw composes with then and let_value after retirement", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  outcomes out;
  int continuations{};
  auto sender = controlled_sender{ backend } | stdexec::then([&]() noexcept -> void { ++continuations; })
                | stdexec::let_value([&]() noexcept -> auto {
                    ++continuations;
                    return stdexec::just();
                  });
  auto connected = stdexec::connect(std::move(sender), receiver{ .out_ = &out, .token_ = {} });
  stdexec::start(connected);
  REQUIRE(continuations == 0);
  REQUIRE(out.total() == 0);
  backend.retire();
  REQUIRE(continuations == 2);
  REQUIRE(out.values_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw lifecycle composes with sync_wait", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  backend.ready_ = true;
  auto result = stdexec::sync_wait(controlled_sender{ backend });
  REQUIRE(result.has_value());
  REQUIRE(backend.retired_);
}

TEST_CASE("draw operation can be destroyed by its terminal callback", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  SECTION("deferred cancellation") {}
  SECTION("inline retirement") { backend.ready_ = true; }
  SECTION("inline no frame") { backend.no_frame_ = true; }
  outcomes out;
  stdexec::inplace_stop_source stop;
  auto resource = std::make_shared<int>(0);
  std::weak_ptr<int> const lifetime = resource;
  using operation = controlled_sender::operation<receiver>;
  auto connected = std::make_unique<operation>(
    stdexec::connect(controlled_sender{ backend, resource }, receiver{ .out_ = &out, .token_ = stop.get_token() }));
  resource.reset();
  out.terminal_ = [&]() -> void { connected.reset(); };
  stdexec::start(*connected);
  if (!backend.ready_ && !backend.no_frame_) {
    stop.request_stop();
    REQUIRE_FALSE(lifetime.expired());
    REQUIRE(out.total() == 0);
    backend.retire();
    REQUIRE(out.stops_ == 1);
  } else {
    REQUIRE(out.values_ == 1);
  }
  REQUIRE(lifetime.expired());
  REQUIRE(!connected);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw execution failure takes precedence over cancellation", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  backend.fail_present_ = true;
  outcomes out;
  stdexec::inplace_stop_source stop;
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = stop.get_token() });
  stdexec::start(connected);
  stop.request_stop();
  REQUIRE(out.total() == 0);
  backend.retire();
  REQUIRE(out.errors_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw invalid context fails without touching the backend", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  outcomes out;
  receiver rcvr{ .out_ = &out, .token_ = {} };
  vkexec::detail::start_draw_async_impl(false, backend, [](vkexec::frame &) -> void {}, rcvr);
  REQUIRE(backend.acquisitions_ == 0);
  REQUIRE(backend.submissions_ == 0);
  REQUIRE(out.errors_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("every public draw sender handles immediate error and stop", "[vkexec][graphics][draw]")
{
  stdexec::inplace_stop_source stop;
  SECTION("invalid context") {}
  SECTION("pre-requested stop") { stop.request_stop(); }
  auto check = [&]<class Sender>() -> void {
    outcomes out;
    auto connected = stdexec::connect(Sender{}, receiver{ .out_ = &out, .token_ = stop.get_token() });
    REQUIRE(out.total() == 0);
    stdexec::start(connected);
    REQUIRE(out.total() == 1);
    REQUIRE(out.stops_ == (stop.stop_requested() ? 1 : 0));
    REQUIRE(out.errors_ == (stop.stop_requested() ? 0 : 1));
  };
  check.template operator()<vkexec::draw_sender>();
  check.template operator()<vkexec::draw_mesh_sender>();
  check.template operator()<vkexec::draw_layers_sender>();
  check.template operator()<vkexec::draw_bind_sender>();
  check.template operator()<vkexec::draw_mesh_bind_sender>();
}

TEST_CASE("draw recovers an acquired frame before reporting failure", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  SECTION("submission") { backend.fail_submit_ = true; }
#if VKEXEC_HAS_EXCEPTIONS
  SECTION("recording") { backend.throw_record_ = true; }
#endif
  SECTION("missing fence contract") { backend.success_without_fence_ = true; }
  outcomes failed;
  auto first = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &failed, .token_ = {} });
  stdexec::start(first);
  REQUIRE(backend.aborts_ == 1);
  REQUIRE(failed.total() == 0);
  backend.retire();
  REQUIRE_FALSE(backend.frame_open_);
  REQUIRE_FALSE(backend.invalidated_);
  REQUIRE(failed.errors_ == 1);
  REQUIRE(failed.total() == 1);

  backend.fail_submit_ = backend.throw_record_ = backend.success_without_fence_ = false;
  backend.retired_ = false;
  outcomes retried;
  auto second = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &retried, .token_ = {} });
  stdexec::start(second);
  REQUIRE(retried.total() == 0);
  backend.retire();
  REQUIRE(retried.values_ == 1);
}

TEST_CASE("failed presentation invalidates only after retirement and permits recreation", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  backend.fail_present_ = true;
  outcomes failed;
  auto first = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &failed, .token_ = {} });
  stdexec::start(first);
  REQUIRE(backend.frame_open_);
  REQUIRE_FALSE(backend.invalidated_);
  REQUIRE(failed.total() == 0);
  backend.retire();
  REQUIRE_FALSE(backend.frame_open_);
  REQUIRE(backend.invalidated_);
  REQUIRE(failed.errors_ == 1);
  // Model the presenter's explicit resize/recreate boundary.
  backend.invalidated_ = backend.fail_present_ = backend.retired_ = false;
  outcomes retried;
  auto second = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &retried, .token_ = {} });
  stdexec::start(second);
  backend.retire();
  REQUIRE(retried.values_ == 1);
}

TEST_CASE("failed abort invalidates without leaving the frame open", "[vkexec][graphics][draw]")
{
  controlled_backend backend;
  backend.fail_submit_ = backend.fail_abort_ = true;
  outcomes out;
  auto connected = stdexec::connect(controlled_sender{ backend }, receiver{ .out_ = &out, .token_ = {} });
  stdexec::start(connected);
  REQUIRE_FALSE(backend.frame_open_);
  REQUIRE(backend.invalidated_);
  REQUIRE_FALSE(backend.armed_);
  REQUIRE(out.errors_ == 1);
  REQUIRE(out.total() == 1);
}

TEST_CASE("draw adaptor preserves predecessor completion before acquisition", "[vkexec][graphics][draw]")
{
  auto check = [&]<class Closure>() -> void {
    using generic_draw = decltype(stdexec::just() | stdexec::continues_on(vkexec::scheduler{ nullptr }) | Closure{});
    STATIC_REQUIRE(stdexec::sender_in<generic_draw, stdexec::env<>>);
    SECTION("error bypasses draw")
    {
      auto work =
        draw_dependency{ stdexec::just_error(vkexec::make_error(vkexec::errc::unsupported, "predecessor failed")) }
        | Closure{};
      auto outcome = vkexec::try_sync_wait(std::move(work));
      REQUIRE(outcome.failed());
      REQUIRE(outcome.error_->code_ == vkexec::make_error_code(vkexec::errc::unsupported));
      REQUIRE(outcome.error_->detail_ == "predecessor failed");
    }
    SECTION("stop bypasses draw")
    {
      auto work = draw_dependency{ stdexec::just_stopped() } | Closure{};
      auto outcome = vkexec::try_sync_wait(std::move(work));
      REQUIRE(outcome.stopped_);
      REQUIRE_FALSE(outcome.failed());
    }
    SECTION("construction and connection do not start predecessor")
    {
      bool invoked = false;
      auto pred =
        stdexec::just(std::make_unique<int>(predecessor_value))
        | stdexec::then([&](std::unique_ptr<int> value) noexcept -> void { invoked = *value == predecessor_value; });
      auto work = draw_dependency{ std::move(pred) } | Closure{};
      outcomes out;
      auto operation = stdexec::connect(std::move(work), receiver{ .out_ = &out, .token_ = {} });
      REQUIRE_FALSE(invoked);
      REQUIRE(out.total() == 0);
      stdexec::start(operation);
      REQUIRE(invoked);
      // Successful predecessor reaches draw, which rejects the null context.
      REQUIRE(out.errors_ == 1);
      REQUIRE(out.total() == 1);
    }
  };
  check.template operator()<vkexec::draw_closure>();
  check.template operator()<vkexec::draw_mesh_closure>();
  check.template operator()<vkexec::draw_layers_closure>();
  check.template operator()<vkexec::draw_bind_closure>();
  check.template operator()<vkexec::draw_mesh_bind_closure>();
}
