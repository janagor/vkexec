// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "native_memory.hpp"
#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/queue_context.hpp>

#include <vulkan/vulkan_core.h>

#include <utility>

namespace {

constexpr VkDeviceSize bytes = 256;

}// namespace

TEST_CASE("native buffer device address works with bufferDeviceAddress enabled", "[vkexec][buffer_device_address][gpu]")
{
  auto ctx = vkexec::test::require_context({ .buffer_device_address_ = true });
  auto buffer = vkexec::test::require_value(vkexec::examples::allocated_buffer::make(ctx.physical_device(),
    ctx->device(),
    bytes,
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
  VkBufferDeviceAddressInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  info.buffer = buffer.handle();
  REQUIRE(vkGetBufferDeviceAddress(ctx->device(), &info) != 0);
}

// NOLINTEND(readability-function-cognitive-complexity)
