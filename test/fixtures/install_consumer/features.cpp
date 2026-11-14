// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <vkexec_features/buffer_device_address.hpp>

volatile decltype(&vkexec::feat::feature_traits<vkexec::feat::buffer_device_address>::available) probe =
  &vkexec::feat::feature_traits<vkexec::feat::buffer_device_address>::available;

auto main() -> int { return probe == nullptr; }

// NOLINTEND(readability-function-cognitive-complexity)
