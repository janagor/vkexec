// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/feature.hpp>

#include <utility>

TEST_CASE("owned context reports enabled capabilities", "[vkexec][capabilities][gpu]")
{
  auto ctx = vkexec::test::require_context();
  REQUIRE(ctx->capabilities().api_version_ == ctx->api_version());
  REQUIRE_FALSE(ctx->capabilities().buffer_device_address_);
  REQUIRE_FALSE(vkexec::feat::available<vkexec::feat::buffer_device_address>(*ctx));
}

TEST_CASE("adopted context uses declared capabilities", "[vkexec][capabilities][gpu]")
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 2;
  vkexec::feat::configure<vkexec::feat::buffer_device_address>(requirements);
  auto owner =
    vkexec::test::sync_wait_value(vkexec::factory::make_context({ .requirements_ = std::move(requirements) }));
  REQUIRE(owner->capabilities().buffer_device_address_);
  vkexec::context_adopt_info info{};
  info.instance_ = owner->instance();
  info.physical_device_ = owner->physical_device();
  info.device_ = owner->device();
  info.capabilities_ = owner->capabilities();
  info.compute_queue_ = owner->compute_queue();
  info.compute_queue_family_ = owner->queue_family();
  info.graphics_queue_ = owner->graphics_queue();
  info.graphics_queue_family_ = owner->graphics_queue_family();
  info.present_queue_ = owner->present_queue();
  info.present_queue_family_ = owner->present_queue_family();

  auto adopted = vkexec::test::sync_wait_value(vkexec::factory::adopt_context(info));
  REQUIRE(adopted->capabilities().api_version_ == owner->capabilities().api_version_);
  REQUIRE(adopted->capabilities().buffer_device_address_ == owner->capabilities().buffer_device_address_);
  REQUIRE(vkexec::feat::available<vkexec::feat::buffer_device_address>(*adopted));
  REQUIRE(adopted->capabilities().dynamic_rendering_ == owner->capabilities().dynamic_rendering_);
  REQUIRE_FALSE(adopted->owns_device());

  adopted.reset();
  info.capabilities_.buffer_device_address_ = false;
  auto limited = vkexec::test::sync_wait_value(vkexec::factory::adopt_context(info));
  REQUIRE_FALSE(limited->capabilities().buffer_device_address_);
  REQUIRE_FALSE(vkexec::feat::available<vkexec::feat::buffer_device_address>(*limited));
}

// NOLINTEND(readability-function-cognitive-complexity)
