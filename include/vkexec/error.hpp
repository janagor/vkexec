#ifndef VKEXEC_ERROR_HPP
#define VKEXEC_ERROR_HPP

//! \file
//! Error codes, standard categories, and the `error` value used by senders.

#include <string>
#include <system_error>
#include <type_traits>

namespace vkexec {

//! Category whose values are Vulkan VkResult integers.
[[nodiscard]] auto vulkan_category() noexcept -> std::error_category const &;

//! Builds an error code from a failed VkResult integer (precondition: negative).
[[nodiscard]] auto make_vk_error_code(int vk_result) noexcept -> std::error_code;

/**
 * Error value completed through senders and returned from `result` APIs.
 *
 * Prefer `message()` for display: it returns `detail_` when set, otherwise the
 * category message for `code_`.
 */
struct error
{
  std::error_code code_;
  std::string detail_;

  //! Returns `detail_` if non-empty; otherwise `code_.message()`.
  [[nodiscard]] auto message() const -> std::string
  {
    if (!detail_.empty()) { return detail_; }
    return code_.message();
  }
};

static_assert(std::is_nothrow_move_constructible_v<error>);
static_assert(std::is_nothrow_move_assignable_v<error>);

//! Builds an error from a standard host error code and optional diagnostic text.
[[nodiscard]] auto make_error(std::errc code, std::string detail = {}) -> error;

}// namespace vkexec

#endif// VKEXEC_ERROR_HPP
