#include "glfw_window.hpp"
#include "native_memory.hpp"

#include "example_error.hpp"

#include <VkBootstrap.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/queue_context.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace vkexec::examples {
namespace {

  auto check_vk(VkResult result, char const *operation) -> void
  {
    if (result != VK_SUCCESS) { abort_with_error(vkexec::detail::make_vk_error(result, operation)); }
  }

  template<class T> auto take(vkb::Result<T> result, char const *operation) -> T
  {
    if (!result) {
      std::cerr << operation << ": " << result.error().message() << '\n';
      fail_check(operation);
    }
    return std::move(result).value();
  }

  auto select_depth_format(VkPhysicalDevice device) -> VkFormat
  {
    // Vulkan requires depth-attachment support for at least one of these formats.
    constexpr std::array formats{ VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32 };
    for (VkFormat const format : formats) {
      VkFormatProperties properties{};
      vkGetPhysicalDeviceFormatProperties(device, format, &properties);
      if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0) { return format; }
    }
    fail_check("no supported depth attachment format");
  }

  auto framebuffer_extent(GLFWwindow *window) noexcept -> VkExtent2D
  {
    int width{};
    int height{};
    glfwGetFramebufferSize(window, &width, &height);
    return { .width = static_cast<std::uint32_t>(width), .height = static_cast<std::uint32_t>(height) };
  }

  auto make_render_pass(VkDevice device, VkFormat color_format, VkFormat depth_format) -> VkRenderPass
  {
    bool const depth = depth_format != VK_FORMAT_UNDEFINED;
    std::array attachments{
      VkAttachmentDescription{ .flags = 0,
        .format = color_format,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR },
      VkAttachmentDescription{ .flags = 0,
        .format = depth_format,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference const color{ .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference const depth_ref{ .attachment = 1,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    subpass.pDepthStencilAttachment = depth ? &depth_ref : nullptr;

    VkRenderPassCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    info.attachmentCount = depth ? static_cast<std::uint32_t>(attachments.size()) : 1;
    info.pAttachments = attachments.data();
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    VkRenderPass pass{ VK_NULL_HANDLE };
    check_vk(vkCreateRenderPass(device, &info, nullptr, &pass), "vkCreateRenderPass");
    return pass;
  }

}// namespace

struct glfw_window::state
{
  state() = default;
  state(state const &) = delete;
  auto operator=(state const &) -> state & = delete;
  state(state &&) = delete;
  auto operator=(state &&) -> state & = delete;

  // Depth resources are per swapchain image, so concurrently submitted frames
  // never clear or write the same depth attachment.
  struct image_resources
  {
    swapchain_image color_;
    std::optional<allocated_image> depth_;
    std::optional<image_view> depth_view_;
  };

  struct retired_swapchain
  {
    vkb::Swapchain chain_;
    std::vector<VkSemaphore> present_semaphores_;
  };

  bool glfw_initialized_{};
  GLFWwindow *window_{ nullptr };
  vkb::Instance instance_{};
  VkSurfaceKHR surface_{ VK_NULL_HANDLE };
  vkb::Device device_{};
  std::optional<queue_context> context_;
  std::optional<queue_context> compute_context_;
  std::optional<queue_context> present_context_;
  VkQueue present_{ VK_NULL_HANDLE };
  vkb::Swapchain swapchain_{};
  VkRenderPass pass_{ VK_NULL_HANDLE };
  VkFormat color_format_{ VK_FORMAT_UNDEFINED };
  VkFormat depth_format_{ VK_FORMAT_UNDEFINED };
  VkColorSpaceKHR color_space_{ VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
  VkFence acquisition_{ VK_NULL_HANDLE };
  std::vector<image_resources> images_;
  std::vector<retired_swapchain> retired_;
  std::optional<std::uint32_t> first_presented_image_;
  VkExtent2D framebuffer_extent_{};
  bool recreate_{ false };
  bool use_render_pass_{ true };
  bool async_present_{ false };

  [[nodiscard]] auto context_for_present() noexcept -> queue_context *
  {
    if (present_context_) { return &*present_context_; }
    if (context_ && context_->queue() == present_) { return &*context_; }
    if (compute_context_ && compute_context_->queue() == present_) { return &*compute_context_; }
    return nullptr;
  }

  ~state()
  {
    if (device_.device != VK_NULL_HANDLE) {
      // Legacy WSI has no present fence at shutdown, when no subsequent
      // swapchain image can be reacquired to prove present retirement.
      (void)vkDeviceWaitIdle(device_.device);
      destroy_image_resources();
      if (swapchain_.swapchain != VK_NULL_HANDLE) { vkb::destroy_swapchain(swapchain_); }
      destroy_retired_swapchains();
      if (pass_ != VK_NULL_HANDLE) { vkDestroyRenderPass(device_.device, pass_, nullptr); }
      if (acquisition_ != VK_NULL_HANDLE) { vkDestroyFence(device_.device, acquisition_, nullptr); }
    }
    present_context_.reset();
    compute_context_.reset();
    context_.reset();
    if (device_.device != VK_NULL_HANDLE) { vkb::destroy_device(device_); }
    if (surface_ != VK_NULL_HANDLE) { vkDestroySurfaceKHR(instance_.instance, surface_, nullptr); }
    if (instance_.instance != VK_NULL_HANDLE) { vkb::destroy_instance(instance_); }
    if (window_ != nullptr) { glfwDestroyWindow(window_); }
    if (glfw_initialized_) { glfwTerminate(); }
  }

  auto destroy_image_resources() noexcept -> void
  {
    for (auto const &image : images_) {
      vkDestroyFramebuffer(device_.device, image.color_.framebuffer_, nullptr);
      vkDestroyImageView(device_.device, image.color_.view_, nullptr);
      vkDestroySemaphore(device_.device, image.color_.render_finished_, nullptr);
    }
    images_.clear();
  }

  auto retire_swapchain() -> VkSwapchainKHR
  {
    retired_swapchain retired{ .chain_ = swapchain_, .present_semaphores_ = {} };
    retired.present_semaphores_.reserve(images_.size());
    for (auto const &image : images_) {
      if (image.color_.render_finished_ != VK_NULL_HANDLE) {
        retired.present_semaphores_.push_back(image.color_.render_finished_);
      }
    }
    retired_.push_back(std::move(retired));

    // The device is idle for rendering, so separate the render targets
    // from objects the presentation engine can still reference.
    for (auto &image : images_) { image.color_.render_finished_ = VK_NULL_HANDLE; }
    destroy_image_resources();
    first_presented_image_.reset();
    return std::exchange(swapchain_, {}).swapchain;
  }

  auto destroy_retired_swapchains() noexcept -> void
  {
    for (auto const &retired : retired_) {
      for (VkSemaphore semaphore : retired.present_semaphores_) {
        vkDestroySemaphore(device_.device, semaphore, nullptr);
      }
      vkb::destroy_swapchain(retired.chain_);
    }
    retired_.clear();
  }

  auto initialize(config const &cfg) -> void
  {
    glfwSetErrorCallback([](int, char const *description) -> void {
      if (description != nullptr) { std::cerr << "GLFW: " << description << '\n'; }
    });
    if (glfwInit() != GLFW_TRUE) { fail_check("glfwInit failed"); }
    glfw_initialized_ = true;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    window_ =
      glfwCreateWindow(static_cast<int>(cfg.width_), static_cast<int>(cfg.height_), cfg.title_, nullptr, nullptr);
    if (window_ == nullptr) { fail_check("glfwCreateWindow failed"); }

    std::uint32_t extensions_count{};
    char const *const *extensions = glfwGetRequiredInstanceExtensions(&extensions_count);
    if (extensions == nullptr) { fail_check("GLFW Vulkan surface extensions are unavailable"); }
    vkb::InstanceBuilder builder{};
    builder.set_app_name(cfg.title_)
      .set_headless()
      .require_api_version(1, 3)
      .enable_extensions(extensions_count, extensions);
    if (cfg.validation_layers_) { builder.enable_validation_layers().use_default_debug_messenger(); }
    instance_ = take(builder.build(), "create Vulkan instance");
    check_vk(glfwCreateWindowSurface(instance_.instance, window_, nullptr, &surface_), "glfwCreateWindowSurface");

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan13Features features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features.synchronization2 = VK_TRUE;
    features.dynamicRendering = cfg.dynamic_rendering_ ? VK_TRUE : VK_FALSE;
    features.shaderDemoteToHelperInvocation = cfg.shader_demote_ ? VK_TRUE : VK_FALSE;
    auto physical_device = take(vkb::PhysicalDeviceSelector{ instance_ }
                                  .set_surface(surface_)
                                  .require_present()
                                  .set_minimum_version(1, 3)
                                  .set_required_features(cfg.features_)
                                  .set_required_features_12(features12)
                                  .set_required_features_13(features)
                                  .select(),
      "select presentation-capable Vulkan device");
    device_ = take(vkb::DeviceBuilder{ physical_device }.build(), "create Vulkan device");
    auto const [graphics, graphics_family] =
      take(device_.get_queue_and_index(vkb::QueueType::graphics), "get graphics queue");
    if (cfg.compute_on_graphics_
        && (device_.queue_families.at(graphics_family).queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
      fail_check("this sample requires a graphics queue with compute support");
    }
    if (cfg.async_present_) {
      auto const [compute, family] = take(device_.get_queue_and_index(vkb::QueueType::compute), "get compute queue");
      if (family != graphics_family) { compute_context_.emplace(device_.device, compute, family); }
    }
    auto const [present, present_family] =
      take(device_.get_queue_and_index(vkb::QueueType::present), "get presentation queue");
    present_ = present;
    context_.emplace(device_.device, graphics, graphics_family);
    if (cfg.wsi_senders_ && present_ != graphics && (!compute_context_ || present_ != compute_context_->queue())) {
      present_context_.emplace(device_.device, present_, present_family);
    }

    if (cfg.depth_) { depth_format_ = select_depth_format(physical_device.physical_device); }
    use_render_pass_ = !cfg.dynamic_rendering_;
    async_present_ = cfg.async_present_ || cfg.wsi_senders_;
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check_vk(vkCreateFence(device_.device, &fence_info, nullptr, &acquisition_), "vkCreateFence");
    framebuffer_extent_ = framebuffer_extent(window_);
    if (framebuffer_extent_.width == 0 || framebuffer_extent_.height == 0) {
      fail_check("window has no drawable framebuffer");
    }
    create_swapchain();
  }

  auto create_swapchain(VkSwapchainKHR old_swapchain = VK_NULL_HANDLE) -> void
  {
    auto builder = vkb::SwapchainBuilder{ device_ }
                     .set_old_swapchain(old_swapchain)
                     .set_desired_extent(framebuffer_extent_.width, framebuffer_extent_.height)
                     .set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    if (color_format_ != VK_FORMAT_UNDEFINED) {
      builder.set_desired_format({ .format = color_format_, .colorSpace = color_space_ });
    }
    swapchain_ = take(builder.build(), "create swapchain");
    if (color_format_ != VK_FORMAT_UNDEFINED && swapchain_.image_format != color_format_) {
      fail_check("swapchain format changed during resize");
    }
    color_format_ = swapchain_.image_format;
    color_space_ = swapchain_.color_space;
    if (use_render_pass_ && pass_ == VK_NULL_HANDLE) {
      pass_ = make_render_pass(device_.device, color_format_, depth_format_);
    }

    auto const handles = take(swapchain_.get_images(), "get swapchain images");
    images_.resize(handles.size());
    for (std::size_t index = 0; index < handles.size(); ++index) {
      create_image_resources(images_.at(index), static_cast<std::uint32_t>(index), handles.at(index));
    }
  }

  auto create_image_resources(image_resources &image, std::uint32_t index, VkImage handle) const -> void
  {
    auto &color = image.color_;
    color.index_ = index;
    color.image_ = handle;
    color.extent_ = swapchain_.extent;
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = handle;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = color_format_;
    view.subresourceRange = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1
    };
    check_vk(vkCreateImageView(device_.device, &view, nullptr, &color.view_), "vkCreateImageView");

    if (async_present_) {
      VkSemaphoreCreateInfo semaphore{};
      semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      check_vk(vkCreateSemaphore(device_.device, &semaphore, nullptr, &color.render_finished_), "vkCreateSemaphore");
    }

    if (!use_render_pass_) { return; }
    std::array<VkImageView, 2> views{ color.view_, VK_NULL_HANDLE };
    if (depth_format_ != VK_FORMAT_UNDEFINED) {
      image.depth_.emplace(require_value(allocated_image::make(device_.physical_device.physical_device,
        device_.device,
        image_2d_info(color.extent_, depth_format_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))));
      image.depth_view_.emplace(require_value(
        image_view::make(device_.device, image.depth_->handle(), depth_format_, whole_mip(VK_IMAGE_ASPECT_DEPTH_BIT))));
      views.at(1) = image.depth_view_->handle();
    }
    VkFramebufferCreateInfo framebuffer{};
    framebuffer.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    framebuffer.renderPass = pass_;
    framebuffer.attachmentCount = depth_format_ != VK_FORMAT_UNDEFINED ? static_cast<std::uint32_t>(views.size()) : 1;
    framebuffer.pAttachments = views.data();
    framebuffer.width = color.extent_.width;
    framebuffer.height = color.extent_.height;
    framebuffer.layers = 1;
    check_vk(vkCreateFramebuffer(device_.device, &framebuffer, nullptr, &color.framebuffer_), "vkCreateFramebuffer");
  }
};

glfw_window::glfw_window(config const &cfg) : state_(std::make_unique<state>()) { state_->initialize(cfg); }
glfw_window::~glfw_window() = default;

auto glfw_window::ctx() const noexcept -> queue_context &
{
  assert(state_->context_.has_value());
  return *state_->context_;
}
auto glfw_window::physical_device() const noexcept -> VkPhysicalDevice
{ return state_->device_.physical_device.physical_device; }
auto glfw_window::compute_context() const noexcept -> queue_context &
{ return state_->compute_context_ ? *state_->compute_context_ : ctx(); }
auto glfw_window::present_context() const noexcept -> queue_context &
{
  auto *const context = state_->context_for_present();
  assert(context != nullptr);
  return *context;
}
auto glfw_window::native_window() const noexcept -> GLFWwindow * { return state_->window_; }
auto glfw_window::should_close() const noexcept -> bool { return glfwWindowShouldClose(native_window()) == GLFW_TRUE; }
auto glfw_window::extent() const noexcept -> VkExtent2D { return state_->swapchain_.extent; }
auto glfw_window::render_pass() const noexcept -> VkRenderPass { return state_->pass_; }
auto glfw_window::swapchain() const noexcept -> VkSwapchainKHR { return state_->swapchain_.swapchain; }
auto glfw_window::framebuffer_ready() const noexcept -> bool
{ return state_->framebuffer_extent_.width != 0 && state_->framebuffer_extent_.height != 0; }
auto glfw_window::image_at(std::uint32_t index) const -> swapchain_image { return state_->images_.at(index).color_; }
auto glfw_window::request_recreation() noexcept -> void { state_->recreate_ = true; }

auto glfw_window::wait_idle() const -> void { check_vk(vkDeviceWaitIdle(ctx().device()), "vkDeviceWaitIdle"); }

auto glfw_window::poll_events() -> void
{
  glfwPollEvents();
  VkExtent2D const size = framebuffer_extent(native_window());
  if (size.width == 0 || size.height == 0) {
    state_->framebuffer_extent_ = size;
    return;
  }
  if (size.width != state_->framebuffer_extent_.width || size.height != state_->framebuffer_extent_.height
      || state_->recreate_) {
    wait_idle();
    VkSwapchainKHR old_swapchain = state_->retire_swapchain();
    state_->framebuffer_extent_ = size;
    state_->create_swapchain(old_swapchain);
    state_->recreate_ = false;
  }
}

auto glfw_window::acquire() -> std::optional<swapchain_image>
{
  if (!framebuffer_ready()) { return std::nullopt; }
  auto *const device = ctx().device();
  std::uint32_t index{};
  VkResult const acquired = vkAcquireNextImageKHR(
    device, state_->swapchain_.swapchain, UINT64_MAX, VK_NULL_HANDLE, state_->acquisition_, &index);
  if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
    request_recreation();
    return std::nullopt;
  }
  // A suboptimal image is still usable. Recreate on a framebuffer change
  // or OUT_OF_DATE so a persistent SUBOPTIMAL result can make progress.
  if (acquired != VK_SUBOPTIMAL_KHR) { check_vk(acquired, "vkAcquireNextImageKHR"); }

  check_vk(vkWaitForFences(device, 1, &state_->acquisition_, VK_TRUE, UINT64_MAX), "wait for image acquisition");
  check_vk(vkResetFences(device, 1, &state_->acquisition_), "reset image acquisition fence");
  acquired_ready(index);
  return image_at(index);
}

auto glfw_window::acquired_ready(std::uint32_t index) noexcept -> void
{
  // The replacement has finished its first presentation once that image comes
  // back. This also retires any generations replaced before their first image
  // could be reacquired.
  if (state_->first_presented_image_ == index) {
    state_->destroy_retired_swapchains();
    state_->first_presented_image_.reset();
  }
}

auto glfw_window::present(swapchain_image const &image, VkSemaphore wait) -> void
{
  VkPresentInfoKHR info{};
  info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  info.waitSemaphoreCount = wait != VK_NULL_HANDLE ? 1 : 0;
  info.pWaitSemaphores = wait != VK_NULL_HANDLE ? &wait : nullptr;
  info.swapchainCount = 1;
  info.pSwapchains = &state_->swapchain_.swapchain;
  info.pImageIndices = &image.index_;
  VkResult const presented = [&]() -> VkResult {
    if (auto *const context = state_->context_for_present()) {
      auto const lock = context->lock_queue();
      return vkQueuePresentKHR(state_->present_, &info);
    }
    return vkQueuePresentKHR(state_->present_, &info);
  }();
  present_finished(image.index_, presented);
}

auto glfw_window::present_finished(std::uint32_t index, VkResult status) -> void
{
  if (status == VK_ERROR_OUT_OF_DATE_KHR) {
    request_recreation();
    return;
  }
  if (status != VK_SUBOPTIMAL_KHR) { check_vk(status, "vkQueuePresentKHR"); }
  if (!state_->retired_.empty() && !state_->first_presented_image_) { state_->first_presented_image_ = index; }
}

}// namespace vkexec::examples
