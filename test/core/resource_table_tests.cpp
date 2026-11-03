// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <catch2/catch_test_macros.hpp>

#include <vkexec/resource_table.hpp>

#include <vulkan/vulkan_core.h>

TEST_CASE("resource_table preserves logical storage bindings", "[vkexec][resource_table]")
{
  auto const table =
    vkexec::bindings(vkexec::resource_binding{ .slot_ = 3, .resource_ = vkexec::buffer_resource(VK_NULL_HANDLE, 64) },
      vkexec::resource_binding{ .slot_ = 7, .resource_ = vkexec::buffer_resource(VK_NULL_HANDLE, 128) });

  REQUIRE(table.size() == 2);
  REQUIRE(table.entries().front().slot_ == 3);
  REQUIRE(table.entries().front().resource_.byte_size_ == 64);
  REQUIRE(table.entries().back().slot_ == 7);
  REQUIRE(table.entries().back().resource_.byte_size_ == 128);
}

TEST_CASE("resource_table represents image and sampler kinds", "[vkexec][resource_table]")
{
  auto const table = vkexec::bindings(
    vkexec::resource_binding{ .slot_ = 1, .resource_ = vkexec::storage_image_resource(VK_NULL_HANDLE) },
    vkexec::resource_binding{ .slot_ = 2, .resource_ = vkexec::sampled_image_resource(VK_NULL_HANDLE) },
    vkexec::resource_binding{ .slot_ = 3, .resource_ = vkexec::sampler_resource(VK_NULL_HANDLE) });

  REQUIRE(table.entries().front().resource_.kind_ == vkexec::resource_kind::storage_image);
  REQUIRE(table.entries().subspan(1).front().resource_.kind_ == vkexec::resource_kind::sampled_image);
  REQUIRE(table.entries().back().resource_.kind_ == vkexec::resource_kind::sampler);
}

// NOLINTEND(readability-function-cognitive-complexity)
