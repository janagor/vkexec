#include <VkBootstrap.h>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <vkexec/config.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/synchronization.hpp>
#include <vkexec/device_capabilities.hpp>
#include <vkexec/device_procs.hpp>
#include <vkexec/error.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vulkan/vulkan_core.h>

#include "detail/completion_waiter.hpp"
#include "detail/host_agent.hpp"
#include "detail/vk_bootstrap_context_helpers.hpp"
#include "vkexec/vulkan_requirements.hpp"

namespace vkexec {

context::context(factory_access /*access*/, [[maybe_unused]] uninitialized_tag tag)
  : impl_(context_bootstrap::make_context_state())
{}

auto detail::make_context_factory::operator()() const -> result<std::unique_ptr<::vkexec::context>>
{
  // Factory may allocate; sender::start() catches and maps to set_error.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  auto ctx =
    std::make_unique<::vkexec::context>(::vkexec::context::factory_access{}, ::vkexec::context::uninitialized_tag{});

  VKEXEC_TRY(ctx->init_headless(opts_));
  return ctx;
}

auto detail::adopt_context_factory::operator()() const -> result<std::unique_ptr<::vkexec::context>>
{
  // Factory may allocate; sender::start() catches and maps to set_error.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  auto ctx =
    std::make_unique<::vkexec::context>(::vkexec::context::factory_access{}, ::vkexec::context::uninitialized_tag{});

  VKEXEC_TRY(ctx->init_adopted(info_));
  return ctx;
}

auto context::instance() const noexcept -> VkInstance { return impl_->instance_.instance; }
auto context::physical_device() const noexcept -> VkPhysicalDevice { return impl_->physical_device_.physical_device; }
auto context::device() const noexcept -> VkDevice { return impl_->device_.device; }
auto context::compute_queue() const noexcept -> VkQueue { return impl_->compute_queue_; }
auto context::graphics_queue() const noexcept -> VkQueue { return impl_->graphics_queue_; }
auto context::present_queue() const noexcept -> VkQueue { return impl_->present_queue_; }
auto context::queue_family() const noexcept -> std::uint32_t { return impl_->queue_family_; }
auto context::graphics_queue_family() const noexcept -> std::uint32_t { return impl_->graphics_family_; }
auto context::present_queue_family() const noexcept -> std::uint32_t { return impl_->present_family_; }
auto context::compute_queue_ref() const noexcept -> queue_ref
{ return queue_ref{ .queue_ = compute_queue(), .family_ = queue_family() }; }
auto context::graphics_queue_ref() const noexcept -> queue_ref
{ return queue_ref{ .queue_ = graphics_queue(), .family_ = graphics_queue_family() }; }
auto context::present_queue_ref() const noexcept -> queue_ref
{ return queue_ref{ .queue_ = present_queue(), .family_ = present_queue_family() }; }
auto context::owns_instance() const noexcept -> bool { return impl_->owns_instance_; }
auto context::owns_device() const noexcept -> bool { return impl_->owns_device_; }
auto context::presentation_enabled() const noexcept -> bool { return impl_->presentation_enabled_; }
auto context::capabilities() const noexcept -> device_capabilities const & { return impl_->capabilities_; }
auto context::api_version() const noexcept -> std::uint32_t { return impl_->capabilities_.api_version_; }
auto context::procs() const noexcept -> device_procs const & { return impl_->procs_; }

auto context::extension_procs_entry(std::string_view key, std::function<std::shared_ptr<void>()> const &load) const
  -> std::shared_ptr<void> const &
{
  std::scoped_lock const lock(impl_->extension_procs_mutex_);
  auto const found = impl_->extension_procs_.find(key);
  if (found != impl_->extension_procs_.end()) { return found->second; }
  return impl_->extension_procs_.emplace(std::string{ key }, load()).first->second;
}

auto detail::synchronization_backend_for(context const &ctx) noexcept -> synchronization_backend
{ return ctx.impl_->synchronization_; }

auto context::init_common_resources() -> status
{
  // Shared path for create() and window surface completion after the device exists.
  VKEXEC_TRY(load_device_procs());
  VKEXEC_TRY(impl_->register_known_queues());
  impl_->completion_waiter_ = std::make_unique<detail::completion_waiter>(
    impl_->device_.device, impl_->compute_queue_, impl_->queue_synchronization_.state(impl_->compute_queue_));
  impl_->host_agent_ = std::make_unique<detail::host_agent>();
  return {};
}

auto context::init_headless(scheduler_options const &opts) -> status
{
  impl_->creation_requirements_ = opts.requirements_;
  impl_->capabilities_.api_version_ = context_bootstrap::resolve_api_version(impl_->creation_requirements_);
  context_bootstrap::configure_optional_synchronization2(
    impl_->creation_requirements_, impl_->capabilities_.api_version_);

  scheduler_options effective_opts = opts;
  effective_opts.requirements_ = impl_->creation_requirements_;
  VKEXEC_TRY_ASSIGN(built_instance, context_bootstrap::build_headless_instance(effective_opts, api_version()));
  impl_->instance_ = built_instance;
  impl_->has_instance_ = true;
  impl_->owns_instance_ = true;

  VKEXEC_TRY_ASSIGN(selected_physical,
    context_bootstrap::select_physical_device(
      impl_->instance_, impl_->creation_requirements_, api_version(), VK_NULL_HANDLE, false, impl_->capabilities_));
  impl_->physical_device_ = std::move(selected_physical);
  impl_->synchronization_ = detail::select_synchronization_backend(impl_->capabilities_);


  VKEXEC_TRY(context_bootstrap::build_device_into(impl_->physical_device_, impl_->device_));
  impl_->has_device_ = true;
  impl_->owns_device_ = true;

  VKEXEC_TRY(fetch_queues(false));
  return init_common_resources();
}

auto context::init_adopted(context_adopt_info const &info) -> status
{
  // Borrowed handles: never set owns_* for instance/device.
  if (info.device_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "context::adopt requires a VkDevice"); }
  if (info.compute_queue_ == VK_NULL_HANDLE) {
    return fail(errc::invalid_argument, "context::adopt requires a compute VkQueue");
  }

  impl_->capabilities_ = info.capabilities_;
  impl_->synchronization_ = detail::select_synchronization_backend(impl_->capabilities_);
  impl_->instance_.instance = info.instance_;
  impl_->physical_device_.physical_device = info.physical_device_;
  impl_->device_.device = info.device_;
  impl_->has_instance_ = info.instance_ != VK_NULL_HANDLE;
  impl_->has_device_ = true;

  impl_->compute_queue_ = info.compute_queue_;
  impl_->queue_family_ = info.compute_queue_family_;

  if (info.graphics_queue_ != VK_NULL_HANDLE) {
    impl_->graphics_queue_ = info.graphics_queue_;
    impl_->graphics_family_ = info.graphics_queue_family_;
  } else {
    // Fall back to compute so graphics helpers can still query a queue.
    impl_->graphics_queue_ = impl_->compute_queue_;
    impl_->graphics_family_ = impl_->queue_family_;
  }

  if (info.present_queue_ != VK_NULL_HANDLE) {
    impl_->present_queue_ = info.present_queue_;
    impl_->present_family_ = info.present_queue_family_;
  } else {
    impl_->present_queue_ = impl_->graphics_queue_;
    impl_->present_family_ = impl_->graphics_family_;
  }

  VKEXEC_TRY(load_device_procs());

  VKEXEC_TRY(impl_->register_known_queues());
  impl_->completion_waiter_ = std::make_unique<detail::completion_waiter>(
    impl_->device_.device, impl_->compute_queue_, impl_->queue_synchronization_.state(impl_->compute_queue_));
  impl_->host_agent_ = std::make_unique<detail::host_agent>();
  return {};
}

context::context(factory_access /*access*/,
  instance_only_tag tag,
  scheduler_options const &opts,
  std::vector<char const *> const &instance_extensions)
  : impl_(context_bootstrap::make_context_state())
{
  (void)tag;
  impl_->creation_requirements_ = opts.requirements_;
  impl_->capabilities_.api_version_ = context_bootstrap::resolve_api_version(impl_->creation_requirements_);
  context_bootstrap::configure_optional_synchronization2(impl_->creation_requirements_, api_version());
  scheduler_options effective_opts = opts;
  effective_opts.requirements_ = impl_->creation_requirements_;
  auto built_instance =
    context_bootstrap::build_instance_with_extensions(effective_opts, api_version(), instance_extensions);
  if (!built_instance) { detail::contract_violation("context instance-only construction failed"); }
  impl_->instance_ = expected_take(built_instance);
  impl_->has_instance_ = true;
  impl_->owns_instance_ = true;
}

auto context::complete_for_surface(VkSurfaceKHR surface) -> status
{
  // Second-phase init used by window: instance already exists; select a present-capable device.
  if (surface == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "complete_for_surface requires a surface"); }

  VKEXEC_TRY_ASSIGN(selected_physical,
    context_bootstrap::select_physical_device(
      impl_->instance_, impl_->creation_requirements_, api_version(), surface, true, impl_->capabilities_));
  impl_->physical_device_ = std::move(selected_physical);
  impl_->synchronization_ = detail::select_synchronization_backend(impl_->capabilities_);


  VKEXEC_TRY(context_bootstrap::build_device_into(impl_->physical_device_, impl_->device_));
  impl_->has_device_ = true;
  impl_->owns_device_ = true;

  VKEXEC_TRY(fetch_queues(true));
  VKEXEC_TRY(init_common_resources());
  impl_->presentation_enabled_ = true;
  return {};
}

auto context::fetch_queues(bool want_present) -> status
{
  // Prefer dedicated compute; otherwise share the graphics queue (common on mobile / iGPUs).
  if (auto graphics = impl_->device_.get_queue_and_index(vkb::QueueType::graphics)) {
    impl_->graphics_queue_ = graphics->first;
    impl_->graphics_family_ = graphics->second;
  }

  if (auto compute = impl_->device_.get_queue_and_index(vkb::QueueType::compute)) {
    impl_->compute_queue_ = compute->first;
    impl_->queue_family_ = compute->second;
  } else if (impl_->graphics_queue_ != VK_NULL_HANDLE) {
    impl_->compute_queue_ = impl_->graphics_queue_;
    impl_->queue_family_ = impl_->graphics_family_;
  } else {
    return fail(errc::unsupported, "no compute or graphics queue available");
  }

  if (impl_->graphics_queue_ == VK_NULL_HANDLE) {
    impl_->graphics_queue_ = impl_->compute_queue_;
    impl_->graphics_family_ = impl_->queue_family_;
  }

  if (want_present) {
    auto present = impl_->device_.get_queue_and_index(vkb::QueueType::present);
    if (!present) { return fail(errc::unsupported, "no present queue available"); }
    impl_->present_queue_ = present->first;
    impl_->present_family_ = present->second;
  } else {
    impl_->present_queue_ = impl_->graphics_queue_;
    impl_->present_family_ = impl_->graphics_family_;
  }
  return {};
}

auto context::load_device_procs() -> status
{
  impl_->procs_ = {};
  if (impl_->device_.device == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "device is null"); }

  // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
  impl_->procs_.get_buffer_device_address_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
    vkGetDeviceProcAddr(impl_->device_.device, "vkGetBufferDeviceAddress"));
  if (impl_->procs_.get_buffer_device_address_ == nullptr) {
    impl_->procs_.get_buffer_device_address_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
      vkGetDeviceProcAddr(impl_->device_.device, "vkGetBufferDeviceAddressKHR"));
  }

  if (impl_->synchronization_ != detail::synchronization_backend::legacy) {
    char const *name = impl_->synchronization_ == detail::synchronization_backend::synchronization2_core
                         ? "vkCmdPipelineBarrier2"
                         : "vkCmdPipelineBarrier2KHR";
    impl_->procs_.cmd_pipeline_barrier2_ =
      reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(impl_->device_.device, name));
    if (impl_->procs_.cmd_pipeline_barrier2_ == nullptr) {
      return fail(errc::unsupported, "synchronization2 command is unavailable");
    }
    char const *submit_name = impl_->synchronization_ == detail::synchronization_backend::synchronization2_core
                                ? "vkQueueSubmit2"
                                : "vkQueueSubmit2KHR";
    impl_->procs_.queue_submit2_ =
      reinterpret_cast<PFN_vkQueueSubmit2>(vkGetDeviceProcAddr(impl_->device_.device, submit_name));
    if (impl_->procs_.queue_submit2_ == nullptr) {
      return fail(errc::unsupported, "synchronization2 queue submission is unavailable");
    }
  }
  // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
  return {};
}

}// namespace vkexec
