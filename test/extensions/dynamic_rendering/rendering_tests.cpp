// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>
#include <vkexec_extensions/dynamic_rendering/rendering.hpp>

TEST_CASE("dynamic rendering defaults to one layer", "[vkexec][dynamic_rendering]")
{
  vkexec::rendering_info const info{};
  REQUIRE(info.layer_count_ == 1);
  REQUIRE(info.depth_ == nullptr);
  REQUIRE(info.color_.empty());
}

// NOLINTEND(readability-function-cognitive-complexity)
