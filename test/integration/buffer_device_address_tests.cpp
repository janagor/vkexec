// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "native_memory.hpp"
#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/context.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_features/buffer_device_address.hpp>
#include <vkexec_features/feature.hpp>

#include <vulkan/vulkan_core.h>

#include <utility>

namespace {

constexpr VkDeviceSize bytes = 256;

}// namespace

TEST_CASE("native buffer device address works with bufferDeviceAddress enabled", "[vkexec][buffer_device_address][gpu]")
{
  vkexec::vulkan_requirements requirements{};
  requirements.api_version_major_ = 1;
  requirements.api_version_minor_ = 2;
  vkexec::feat::configure<vkexec::feat::buffer_device_address>(requirements);

  auto ctx = vkexec::test::require_context({ .requirements_ = std::move(requirements) });
  auto buffer = vkexec::test::require_value(vkexec::examples::allocated_buffer::make(
    *ctx, bytes, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
  VkBufferDeviceAddressInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  info.buffer = buffer.handle();
  REQUIRE(vkGetBufferDeviceAddress(ctx->device(), &info) != 0);
}

// NOLINTEND(readability-function-cognitive-complexity)
