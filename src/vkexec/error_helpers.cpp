#include <vkexec/detail/error_helpers.hpp>

#include <vkexec/error.hpp>

#include <vulkan/vulkan_core.h>

#include <string>
#include <string_view>

namespace vkexec::detail {

auto make_vk_error(VkResult result, std::string_view context) -> error
{
  return error{
    .code_ = make_vk_error_code(static_cast<int>(result)),
    .detail_ = std::string(context),
  };
}

}// namespace vkexec::detail
