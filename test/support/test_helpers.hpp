// NOLINTBEGIN(readability-function-cognitive-complexity)

#ifndef VKEXEC_TEST_HELPERS_HPP
#define VKEXEC_TEST_HELPERS_HPP

#include "native_device.hpp"

#include <stdexec/execution.hpp>
#include <vkexec/detail/config.hpp>
#include <vkexec/queue_context.hpp>

#include <catch2/catch_test_macros.hpp>

#include <concepts>
#include <exception>
#include <memory>
#include <optional>
#if VKEXEC_HAS_EXCEPTIONS
#include <stdexcept>
#endif
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vkexec::test {

[[noreturn]] inline auto skip_if_no_vulkan(error const &err) -> void
{
  SKIP(std::string("Vulkan unavailable: ") + err.message());
#ifndef _MSC_VER
  std::terminate();
#endif
}

[[noreturn]] inline auto skip_if_unavailable(error const &err) -> void
{
  SKIP(std::string("Unavailable: ") + err.message());
#ifndef _MSC_VER
  std::terminate();
#endif
}

template<class T> [[nodiscard]] auto require_value(vkexec::detail::result<T> value) -> T
{
  if (!value) { FAIL(value.error().message()); }
  return std::move(*value);
}

// Use only in assertions about a typed error, including no-exceptions builds.
template<class Sender> [[nodiscard]] auto capture_sender_error(Sender &&sender) -> std::optional<error>
{
  std::optional<error> observed;
  auto work = std::forward<Sender>(sender) | stdexec::upon_error([&](auto failure) -> void {
    if constexpr (std::same_as<decltype(failure), error>) {
      observed.emplace(std::move(failure));
    } else {
      std::rethrow_exception(failure);
    }
  });
  (void)stdexec::sync_wait(std::move(work));
  return observed;
}

[[nodiscard]] inline auto require_device(examples::device_options const &opts = {}) -> examples::native_device
{
  auto configured = opts;
  bool const require_validation =
#ifdef VKEXEC_TEST_VALIDATION
    true;
#else
    false;
#endif
  if (require_validation) { configured.validation_layers_ = true; }
  auto outcome = examples::native_device::make(configured);
  if (outcome) { return std::move(*outcome); }

  if (require_validation) {
#if VKEXEC_HAS_EXCEPTIONS
    throw std::runtime_error(std::string("Validation device unavailable: ") + outcome.error().message());
#else
    FAIL(std::string("Validation device unavailable: ") + outcome.error().message());
#endif
  }
  skip_if_no_vulkan(outcome.error());
}

class test_context
{
public:
  explicit test_context(examples::native_device device)
    : device_(std::move(device)), ctx_(device_.device(), device_.queue().queue_, device_.queue().family_)
  {}

  [[nodiscard]] auto operator->() noexcept -> queue_context * { return &ctx_; }
  [[nodiscard]] auto operator*() noexcept -> queue_context & { return ctx_; }
  [[nodiscard]] auto physical_device() const noexcept -> VkPhysicalDevice { return device_.physical_device(); }

private:
  examples::native_device device_;
  queue_context ctx_;
};

[[nodiscard]] inline auto require_context(examples::device_options const &opts = {}) -> test_context
{ return test_context{ require_device(opts) }; }

}// namespace vkexec::test

#endif// VKEXEC_TEST_HELPERS_HPP

// NOLINTEND(readability-function-cognitive-complexity)
