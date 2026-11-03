// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "vkexec/detail/pass_types.hpp"
#include <catch2/catch_test_macros.hpp>


#include <cstdint>
#include <limits>

namespace {

constexpr std::uint32_t local_size = 64;
constexpr std::uint32_t max_work_count = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t max_groups_for_local_size = 67108864U;

static_assert(vkexec::dispatch_groups_for(0U, local_size).x_ == 0U);
static_assert(vkexec::dispatch_groups_for(local_size + 1U, local_size).x_ == 2U);
static_assert(vkexec::dispatch_groups_for(max_work_count, local_size).x_ == max_groups_for_local_size);

}// namespace

TEST_CASE("dispatch_groups_for rounds up work count", "[vkexec][dispatch]")
{
  REQUIRE(vkexec::dispatch_groups_for(0, local_size).x_ == 0);
  REQUIRE(vkexec::dispatch_groups_for(1, local_size).x_ == 1);
  REQUIRE(vkexec::dispatch_groups_for(63, local_size).x_ == 1);
  REQUIRE(vkexec::dispatch_groups_for(local_size, local_size).x_ == 1);
  REQUIRE(vkexec::dispatch_groups_for(local_size + 1, local_size).x_ == 2);
  REQUIRE(vkexec::dispatch_groups_for(local_size * 2, local_size).x_ == 2);
  REQUIRE(vkexec::dispatch_groups_for((local_size * 2) + 1, local_size).x_ == 3);
}

TEST_CASE("dispatch_groups_for does not overflow when rounding up", "[vkexec][dispatch]")
{
  REQUIRE(vkexec::dispatch_groups_for(max_work_count, 1U).x_ == max_work_count);
  REQUIRE(vkexec::dispatch_groups_for(max_work_count, 2U).x_ == 2147483648U);
  REQUIRE(vkexec::dispatch_groups_for(max_work_count - 1U, 3U).x_ == 1431655765U);
  REQUIRE(vkexec::dispatch_groups_for(max_work_count, local_size).x_ == max_groups_for_local_size);
  REQUIRE(vkexec::dispatch_groups_for(max_work_count, max_work_count).x_ == 1U);
}

// NOLINTEND(readability-function-cognitive-complexity)
