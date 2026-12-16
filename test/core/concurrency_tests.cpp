// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace {

constexpr int thread_count = 4;
constexpr int default_iterations = 8;

[[nodiscard]] auto stress_iterations() -> int
{
#ifdef _MSC_VER
  char *value = nullptr;
  std::size_t size = 0;
  if (_dupenv_s(&value, &size, "VKEXEC_CONCURRENCY_ITERATIONS") != 0) { return default_iterations; }
  std::unique_ptr<char, decltype(&std::free)> owned_value{ value, &std::free };
  if (!owned_value) { return default_iterations; }
  std::string_view const input{ owned_value.get() };
#else
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  auto const *value = std::getenv("VKEXEC_CONCURRENCY_ITERATIONS");
  if (value == nullptr) { return default_iterations; }
  std::string_view const input{ value };
#endif
  int parsed = 0;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  auto const result = std::from_chars(input.data(), input.data() + input.size(), parsed);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  if (result.ec == std::errc{} && result.ptr == input.data() + input.size() && parsed > 0) { return parsed; }
  return default_iterations;
}

}// namespace

TEST_CASE("native recordings submit from concurrent host threads", "[vkexec][concurrency][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::barrier start{ thread_count };
  std::atomic<int> completed{ 0 };
  auto record = [&]() -> void {
    start.arrive_and_wait();
    for (int iteration = 0; iteration < stress_iterations(); ++iteration) {
      auto work = stdexec::schedule(ctx->get_scheduler()) | vkexec::record([](VkCommandBuffer) {});
      if (!stdexec::sync_wait(std::move(work))) { return; }
      completed.fetch_add(1, std::memory_order_relaxed);
    }
  };
  std::array<std::thread, thread_count> threads;
  std::ranges::for_each(threads, [&record](std::thread &thread) -> void { thread = std::thread(record); });
  for (auto &thread : threads) { thread.join(); }
  REQUIRE(completed.load() == thread_count * stress_iterations());
}

TEST_CASE("queue guards and host enqueue withstand contention", "[vkexec][concurrency][gpu]")
{
  auto device = vkexec::test::require_device();
  auto const queue = device.queue();
  auto ctx = std::make_unique<vkexec::queue_context>(device.device(), queue.queue_, queue.family_);
  std::barrier start{ thread_count };
  std::atomic<int> enqueued{ 0 };
  std::atomic<int> executed{ 0 };
  auto work = [&]() -> void {
    start.arrive_and_wait();
    for (int iteration = 0; iteration < stress_iterations(); ++iteration) {
      {
        auto guard = ctx->lock_queue();
      }
      auto result = vkexec::detail::post_host(
        ctx.get(), [&executed]() noexcept -> void { executed.fetch_add(1, std::memory_order_relaxed); });
      if (result) { enqueued.fetch_add(1, std::memory_order_relaxed); }
    }
  };
  std::array<std::thread, thread_count> threads;
  std::ranges::for_each(threads, [&work](std::thread &thread) -> void { thread = std::thread(work); });
  for (auto &thread : threads) { thread.join(); }
  REQUIRE(enqueued.load() == thread_count * stress_iterations());
  // The context destructor drains accepted host work.
  ctx.reset();
  REQUIRE(executed.load() == enqueued.load());
}
