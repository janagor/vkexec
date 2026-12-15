// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/sync_wait.hpp>

#include <vulkan/vulkan_core.h>

#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#ifdef __unix__
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

TEST_CASE("vkexec error category maps errc values", "[vkexec][error]")
{
  REQUIRE(std::string_view(vkexec::category().name()) == "vkexec");
  REQUIRE(vkexec::make_error_code(vkexec::errc::invalid_argument).message() == "invalid argument");
  REQUIRE(vkexec::make_error_code(vkexec::errc::io_error).message() == "I/O error");
  REQUIRE(vkexec::make_error_code(vkexec::errc::parse_error).message() == "parse error");
  REQUIRE(vkexec::make_error_code(vkexec::errc::unsupported).message() == "unsupported operation");
  REQUIRE(vkexec::make_error_code(vkexec::errc::out_of_range).message() == "out of range");
  REQUIRE(vkexec::make_error_code(vkexec::errc::empty_result).message() == "empty result");
  REQUIRE(std::error_code(999, vkexec::category()).message() == "unknown vkexec error");
  std::error_code const converted = vkexec::errc::invalid_argument;
  REQUIRE(converted == vkexec::make_error_code(vkexec::errc::invalid_argument));
}

TEST_CASE("make_error prefers detail over category message", "[vkexec][error]")
{
  vkexec::error const with_detail = vkexec::make_error(vkexec::errc::parse_error, "bad glsl");
  REQUIRE(with_detail.message() == "bad glsl");

  vkexec::error const without_detail = vkexec::make_error(vkexec::errc::parse_error);
  REQUIRE(without_detail.message() == "parse error");
}

TEST_CASE("vulkan error category maps VkResult values", "[vkexec][error][vulkan]")
{
  REQUIRE(std::string_view(vkexec::vulkan_category().name()) == "vkexec.vulkan");
  REQUIRE(vkexec::make_vk_error_code(VK_ERROR_DEVICE_LOST).message() == "device lost");
  REQUIRE(vkexec::make_vk_error_code(VK_ERROR_OUT_OF_DEVICE_MEMORY).message() == "out of device memory");
  REQUIRE(vkexec::make_vk_error_code(VK_ERROR_VALIDATION_FAILED_EXT).message() == "validation failed");
  REQUIRE(vkexec::make_vk_error_code(VK_ERROR_UNKNOWN).message() == "unknown error");
  REQUIRE(vkexec::make_vk_error_code(-123456789).message() == "vulkan error");
}

#ifdef __unix__
TEST_CASE("nonfailure Vulkan results violate the error-code contract", "[vkexec][error][vulkan]")
{
  for (int const value : { VK_SUCCESS, VK_TIMEOUT }) {
    auto const child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
      auto const code = vkexec::make_vk_error_code(value);
      _exit(code ? 0 : 1);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    // NOLINTNEXTLINE(misc-include-cleaner) -- WIFSIGNALED is provided by sys/wait.h.
    REQUIRE(WIFSIGNALED(status));
    // NOLINTNEXTLINE(misc-include-cleaner) -- WTERMSIG is provided by sys/wait.h.
    REQUIRE(WTERMSIG(status) == SIGABRT);
  }
}
#endif

TEST_CASE("make_vk_error attaches optional context detail", "[vkexec][error][vulkan]")
{
  vkexec::error const with_context = vkexec::make_vk_error(VK_ERROR_DEVICE_LOST, "submit failed");
  REQUIRE(with_context.code_ == vkexec::make_vk_error_code(VK_ERROR_DEVICE_LOST));
  REQUIRE(with_context.message() == "submit failed");

  vkexec::error const without_context = vkexec::make_vk_error(VK_ERROR_DEVICE_LOST, {});
  REQUIRE(without_context.message() == "device lost");
}


TEST_CASE("borrowed queue context accepts a valid Vulkan device", "[vkexec][error][gpu]")
{
  auto ctx = vkexec::test::require_context();
  REQUIRE(ctx->device() != VK_NULL_HANDLE);
}

// NOLINTEND(readability-function-cognitive-complexity)
