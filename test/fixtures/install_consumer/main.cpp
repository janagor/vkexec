// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <vkexec/execution.hpp>
#include <vkexec/queue_context.hpp>

#include <stdexec/execution.hpp>

#include <type_traits>

consteval auto cxx20_probe() -> int { return 20; }

static_assert(cxx20_probe() == 20);

auto main() -> int
{
  static_assert(!std::is_copy_constructible_v<vkexec::queue_context>);
  return 0;
}

// NOLINTEND(readability-function-cognitive-complexity)
