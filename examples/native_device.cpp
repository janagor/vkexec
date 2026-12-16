#include "native_device.hpp"

#include <VkBootstrap.h>
#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/detail/result.hpp>
#include <vkexec/error.hpp>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace vkexec::examples {
namespace {

  template<class T> auto bootstrap_error(vkb::Result<T> const &failed) -> vkexec::detail::unexpected<error>
  {
    auto message = failed.error().message();
    if (failed.vk_result() != VK_SUCCESS) { return vkexec::detail::fail(failed.vk_result(), std::move(message)); }
    return vkexec::detail::fail(std::errc::operation_not_supported, std::move(message));
  }

  auto configure_extra_queue(vkb::DeviceBuilder &builder,
    std::vector<VkQueueFamilyProperties> const &families,
    std::uint32_t primary) -> std::pair<std::uint32_t, std::uint32_t>
  {
    std::uint32_t second = VK_QUEUE_FAMILY_IGNORED;
    std::uint32_t index = 0;
    constexpr auto command_queues =
      static_cast<VkQueueFlags>(VK_QUEUE_COMPUTE_BIT) | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT;
    for (std::uint32_t family = 0; family < families.size(); ++family) {
      auto const &properties = families.at(family);
      if (family != primary && properties.queueCount != 0 && (properties.queueFlags & command_queues) != 0) {
        second = family;
        break;
      }
    }
    if (second == VK_QUEUE_FAMILY_IGNORED && families.at(primary).queueCount > 1) {
      second = primary;
      index = 1;
    }
    if (index != 0) {
      std::vector<vkb::CustomQueueDescription> queues;
      constexpr std::array priorities{ 1.0F, 1.0F };
      queues.emplace_back(primary, priorities.size(), priorities.data());
      builder.custom_queue_setup(std::move(queues));
    }
    return { second, index };
  }

}// namespace

struct native_device::state
{
  state() = default;
  state(state const &) = delete;
  auto operator=(state const &) -> state & = delete;
  state(state &&) = delete;
  auto operator=(state &&) -> state & = delete;
  vkb::Instance instance_{};
  vkb::Device device_{};
  queue_ref queue_{};
  queue_ref second_{};

  ~state()
  {
    if (device_.device != VK_NULL_HANDLE) { vkb::destroy_device(device_); }
    if (instance_.instance != VK_NULL_HANDLE) { vkb::destroy_instance(instance_); }
  }
};

native_device::native_device(std::unique_ptr<state> impl) noexcept : impl_(std::move(impl)) {}
native_device::~native_device() = default;
native_device::native_device(native_device &&) noexcept = default;
auto native_device::operator=(native_device &&) noexcept -> native_device & = default;

auto native_device::make(device_options const &options) -> vkexec::detail::result<native_device>
{
  auto impl = std::make_unique<state>();
  vkb::InstanceBuilder instance_builder{};
  instance_builder.set_app_name("vkexec native Vulkan example").set_headless().require_api_version(1, 3);
  if (options.validation_layers_) { instance_builder.enable_validation_layers().use_default_debug_messenger(); }

  auto instance = instance_builder.build();
  if (!instance) { return bootstrap_error(instance); }
  impl->instance_ = std::move(instance).value();

  VkPhysicalDeviceVulkan12Features features12{};
  features12.timelineSemaphore = VK_TRUE;
  features12.bufferDeviceAddress = options.buffer_device_address_ ? VK_TRUE : VK_FALSE;
  VkPhysicalDeviceVulkan13Features features13{};
  features13.synchronization2 = VK_TRUE;
  features13.dynamicRendering = options.dynamic_rendering_ ? VK_TRUE : VK_FALSE;
  auto selected = vkb::PhysicalDeviceSelector{ impl->instance_ }
                    .set_minimum_version(1, 3)
                    .set_required_features_12(features12)
                    .set_required_features_13(features13)
                    .select();
  if (!selected) { return bootstrap_error(selected); }
  auto physical = std::move(selected).value();
  auto const families = physical.get_queue_families();
  VkQueueFlags const required = options.graphics_ ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT;
  auto const family = std::ranges::find_if(families, [required](VkQueueFamilyProperties const &properties) -> bool {
    return properties.queueCount != 0 && (properties.queueFlags & required) != 0;
  });
  if (family == families.end()) {
    return vkexec::detail::fail(std::errc::operation_not_supported, "requested Vulkan queue family unavailable");
  }
  auto const family_index = static_cast<std::uint32_t>(family - families.begin());

  vkb::DeviceBuilder device_builder{ physical };
  auto const [second_family, second_index] = options.additional_queue_
                                               ? configure_extra_queue(device_builder, families, family_index)
                                               : std::pair{ VK_QUEUE_FAMILY_IGNORED, 0U };
  auto device = device_builder.build();
  if (!device) { return bootstrap_error(device); }
  impl->device_ = std::move(device).value();
  impl->queue_.family_ = family_index;
  vkGetDeviceQueue(impl->device_.device, family_index, 0, &impl->queue_.queue_);
  if (second_family != VK_QUEUE_FAMILY_IGNORED) {
    impl->second_.family_ = second_family;
    vkGetDeviceQueue(impl->device_.device, second_family, second_index, &impl->second_.queue_);
  }
  return native_device{ std::move(impl) };
}

auto native_device::instance() const noexcept -> VkInstance { return impl_->instance_.instance; }
auto native_device::physical_device() const noexcept -> VkPhysicalDevice
{ return impl_->device_.physical_device.physical_device; }
auto native_device::device() const noexcept -> VkDevice { return impl_->device_.device; }
auto native_device::queue() const noexcept -> queue_ref { return impl_->queue_; }
auto native_device::second_queue() const noexcept -> queue_ref { return impl_->second_; }

}// namespace vkexec::examples
