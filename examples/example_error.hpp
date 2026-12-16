#ifndef VKEXEC_EXAMPLES_EXAMPLE_ERROR_HPP
#define VKEXEC_EXAMPLES_EXAMPLE_ERROR_HPP

#include <vkexec/detail/config.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>

#include <iostream>
#include <system_error>
#include <utility>

namespace vkexec::examples {

[[noreturn]] inline auto abort_with_error(error const &err) -> void
{
  std::cerr << err.message() << '\n';
  std::abort();
}

#if VKEXEC_HAS_EXCEPTIONS
[[noreturn]] inline auto throw_example_error(error const &err) -> void
{
  if (err.detail_.empty()) { throw std::system_error(err.code_); }
  throw std::system_error(err.code_, err.detail_);
}
#endif

template<class T> [[nodiscard]] auto require_value(detail::result<T> value) -> T
{
  if (!value) {
#if VKEXEC_HAS_EXCEPTIONS
    throw_example_error(value.error());
#else
    abort_with_error(value.error());
#endif
  }
  return std::move(*value);
}

[[noreturn]] inline auto fail_check(char const *message) -> void
{
  error const failure{ .code_ = std::make_error_code(std::errc::operation_not_supported), .detail_ = message };
#if VKEXEC_HAS_EXCEPTIONS
  throw_example_error(failure);
#else
  abort_with_error(failure);
#endif
}

template<class RunFunc> auto run_example(RunFunc &&run_func) -> int
{
#if VKEXEC_HAS_EXCEPTIONS
  try {
    return std::forward<RunFunc>(run_func)();
  } catch (error const &err) {
    std::cerr << "vkexec execution failed: " << err.message() << '\n';
    return 1;
  } catch (std::exception const &err) {
    std::cerr << "vkexec example failed: " << err.what() << '\n';
    return 1;
  }
#else
  return std::forward<RunFunc>(run_func)();
#endif
}

}// namespace vkexec::examples

#endif// VKEXEC_EXAMPLES_EXAMPLE_ERROR_HPP
