// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <vkexec/error.hpp>

volatile decltype(&vkexec::vulkan_category) probe = &vkexec::vulkan_category;

auto main() -> int { return probe == nullptr; }

// NOLINTEND(readability-function-cognitive-complexity)
