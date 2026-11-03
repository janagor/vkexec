// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/feature.hpp>
#include <vkexec_features/timeline_semaphore.hpp>

#include <utility>

TEST_CASE("owned context reports enabled capabilities", "[vkexec][capabilities][gpu]")
{
  auto ctx = vkexec::test::require_context();
  REQUIRE(ctx->capabilities().api_version_ == ctx->api_version());
  REQUIRE_FALSE(ctx->capabilities().timeline_semaphore_);
  REQUIRE_FALSE(vkexec::feat::available<vkexec::feat::timeline_semaphore>(*ctx));
}

TEST_CASE("adopted context uses declared capabilities", "[vkexec][capabilities][gpu]")
{
  vkexec::vulkan_requirements requirements{};
  vkexec::feat::configure<vkexec::feat::timeline_semaphore>(requirements);
  auto owner =
    vkexec::test::sync_wait_value(vkexec::factory::make_context({ .requirements_ = std::move(requirements) }));
  REQUIRE(owner->capabilities().timeline_semaphore_);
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
  REQUIRE(adopted->capabilities().synchronization2_ == owner->capabilities().synchronization2_);
  REQUIRE(adopted->capabilities().timeline_semaphore_ == owner->capabilities().timeline_semaphore_);
  REQUIRE(vkexec::feat::available<vkexec::feat::timeline_semaphore>(*adopted));
  REQUIRE(adopted->capabilities().buffer_device_address_ == owner->capabilities().buffer_device_address_);
  REQUIRE(adopted->capabilities().dynamic_rendering_ == owner->capabilities().dynamic_rendering_);
  REQUIRE_FALSE(adopted->owns_device());

  adopted.reset();
  info.capabilities_.timeline_semaphore_ = false;
  auto limited = vkexec::test::sync_wait_value(vkexec::factory::adopt_context(info));
  REQUIRE_FALSE(limited->capabilities().timeline_semaphore_);
  REQUIRE_FALSE(vkexec::feat::available<vkexec::feat::timeline_semaphore>(*limited));
}

// NOLINTEND(readability-function-cognitive-complexity)
