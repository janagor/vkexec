// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/bundles/vulkan_12.hpp>
#include <vkexec_features/feature.hpp>

#include <memory>
#include <utility>

TEST_CASE("feat::configure_vulkan_12 enables buffer device addresses", "[vkexec][feature][gpu]")
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 2;
  vkexec::feat::configure_vulkan_12(requirements);

  auto ctx = vkexec::test::sync_wait_value(vkexec::factory::make_context({ .requirements_ = std::move(requirements) }));
  REQUIRE(ctx->capabilities().buffer_device_address_);
  REQUIRE(vkexec::feat::available<vkexec::feat::buffer_device_address>(*ctx));
}

// NOLINTEND(readability-function-cognitive-complexity)
