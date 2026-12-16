#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>
#include <exec/static_thread_pool.hpp>
#include <stdexec/execution.hpp>
#include <stdexec/stop_token.hpp>
#include <vkexec/error.hpp>
#include <vkexec/record.hpp>
#include <vkexec/scheduler.hpp>

#include <concepts>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vulkan/vulkan_core.h>

TEST_CASE("standard stdexec connects a host GPU host chain", "[vkexec][sender][gpu]")
{
  auto ctx = vkexec::test::require_context();
  exec::static_thread_pool host{ 1 };
  auto const gpu_scheduler = ctx->get_scheduler();
  auto const host_scheduler = host.get_scheduler();
  auto const caller = std::this_thread::get_id();
  std::thread::id upstream_thread;
  std::thread::id recording_thread;
  std::thread::id downstream_thread;
  constexpr int input = 41;
  int observed{};

  auto work = stdexec::starts_on(host_scheduler, stdexec::just(input)) | stdexec::then([&](int value) -> int {
    upstream_thread = std::this_thread::get_id();
    return value + 1;
  }) | stdexec::let_value([&](int value) -> auto {
    return stdexec::schedule(gpu_scheduler) | vkexec::record([&, value](VkCommandBuffer) -> void {
      recording_thread = std::this_thread::get_id();
      observed = value;
    });
  }) | stdexec::continues_on(host_scheduler)
              | stdexec::then([&]() -> int {
                  downstream_thread = std::this_thread::get_id();
                  return observed;
                });

  auto result = stdexec::sync_wait(work);
  REQUIRE(result);
  CHECK(std::get<0>(*result) == input + 1);
  CHECK(upstream_thread != caller);
  CHECK(recording_thread != upstream_thread);
  CHECK(downstream_thread == upstream_thread);
}

TEST_CASE("standard sync_wait returns empty for a stopped queue sender", "[vkexec][sender][gpu]")
{
  auto ctx = vkexec::test::require_context();
  stdexec::inplace_stop_source source;
  source.request_stop();
  auto stopped = [&]() -> auto {
    return stdexec::write_env(
      stdexec::schedule(ctx->get_scheduler()), stdexec::prop{ stdexec::get_stop_token, source.get_token() });
  };
  REQUIRE_FALSE(stdexec::sync_wait(stopped()));
  bool recovered{};
  REQUIRE(stdexec::sync_wait(stopped() | stdexec::upon_stopped([&]() noexcept -> void { recovered = true; })));
  CHECK(recovered);
}

TEST_CASE("standard upon_error recovers the queue sender error", "[vkexec][sender]")
{
  auto const scheduler = vkexec::detail::scheduler_access::make(nullptr);
  std::error_code code;
  auto work = stdexec::schedule(scheduler) | stdexec::upon_error([&](auto const &failure) noexcept -> void {
    if constexpr (std::same_as<std::remove_cvref_t<decltype(failure)>, vkexec::error>) { code = failure.code_; }
  });
  REQUIRE(stdexec::sync_wait(work));
  CHECK(code == std::errc::invalid_argument);
}
