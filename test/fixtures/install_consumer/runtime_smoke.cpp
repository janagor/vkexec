// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <vkexec/error.hpp>

#include <string_view>

auto main() -> int { return std::string_view{ vkexec::vulkan_category().name() } == "vkexec.vulkan" ? 0 : 1; }

// NOLINTEND(readability-function-cognitive-complexity)
