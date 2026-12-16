#include "example_error.hpp"
#include "native_device.hpp"
#include "vma_allocator.hpp"

#include <vkexec/detail/result.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/record.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <utility>

namespace {
namespace example = vkexec::examples;
using example::custom_allocator::vma_allocator;

template<class A>
concept buffer_allocator = requires(A &allocator, VkDeviceSize size, A::buffer_type const &buffer) {
  requires std::movable<typename A::buffer_type>;
  { allocator.allocate_readback(size) } -> std::same_as<vkexec::detail::result<typename A::buffer_type>>;
  { buffer.handle() } -> std::same_as<VkBuffer>;
  { buffer.readback() } -> std::same_as<vkexec::detail::result<std::span<std::byte const>>>;
};
static_assert(buffer_allocator<vma_allocator>);

template<buffer_allocator A> auto fill_and_check(vkexec::queue_context &ctx, A &allocator) -> void
{
  constexpr VkDeviceSize bytes = 64;
  constexpr std::uint32_t pattern = 0x5a5a5a5aU;
  constexpr std::byte expected_byte{ 0x5a };
  auto buffer = example::require_value(allocator.allocate_readback(bytes));

  auto work =
    stdexec::schedule(ctx.get_scheduler()) | vkexec::record([handle = buffer.handle()](VkCommandBuffer cmd) -> void {
      vkCmdFillBuffer(cmd, handle, 0, bytes, pattern);
      VkMemoryBarrier visibility{};
      visibility.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      visibility.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      visibility.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(
        cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &visibility, 0, nullptr, 0, nullptr);
    });

  // Completion establishes GPU retirement before readback and destruction.
  if (!stdexec::sync_wait(std::move(work))) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
  auto data = example::require_value(buffer.readback());
  if (data.size() != bytes
      || !std::ranges::all_of(data, [](std::byte value) -> bool { return value == expected_byte; })) {
    example::fail_check("unexpected buffer contents");
  }
}
}// namespace

auto main() -> int
{
  return example::run_example([]() -> int {
    auto device = example::require_value(example::native_device::make({ .validation_layers_ = true }));
    auto const queue = device.queue();
    vkexec::queue_context ctx{ device.device(), queue.queue_, queue.family_ };
    auto allocator = example::require_value(
      vma_allocator::make(device.instance(), device.physical_device(), ctx.device(), VK_API_VERSION_1_3));
    fill_and_check(ctx, allocator);
    std::cout << "VMA readback verified after GPU completion\n";
    return 0;
  });
}
