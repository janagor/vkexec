#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/result.hpp>
#include <vkexec/sync_wait.hpp>
#include <vkexec/sync_wait_outcome.hpp>
#include <vkexec/vulkan_requirements.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_graphics/swapchain.hpp>
#include <vulkan/vulkan_core.h>


namespace vkexec {
namespace {

  constexpr std::uint32_t color_attachment_index = 0;
  constexpr std::uint32_t depth_attachment_index = 1;
  constexpr std::uint32_t framebuffer_attachment_count = 2;

  auto pick_depth_format(VkPhysicalDevice phys) -> result<VkFormat>
  {
    static constexpr std::array candidates{
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_FORMAT_D24_UNORM_S8_UINT,
    };
    constexpr auto depth_stencil_feature =
      static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
    for (VkFormat const format : candidates) {
      VkFormatProperties properties{};
      vkGetPhysicalDeviceFormatProperties(phys, format, &properties);
      if ((properties.optimalTilingFeatures & depth_stencil_feature) != 0U) { return format; }
    }
    return fail(errc::unsupported, "no supported depth format");
  }

  auto format_has_stencil(VkFormat format) -> bool
  { return format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT; }

}// namespace

auto detail::make_presenter_factory::operator()() -> result<::vkexec::owned::presenter>
{
  ::vkexec::owned::presenter created;
  if (auto initialized = created.init(std::move(cfg_)); !initialized) { return fail(initialized); }
  return created;
}

auto detail::make_headless_presenter_factory::operator()() -> result<::vkexec::owned::presenter>
{
  auto const surface_exts = vulkan_library::required_headless_surface_instance_extensions();
  cfg_.surface_instance_extensions_.assign(surface_exts.begin(), surface_exts.end());
  cfg_.create_surface_ = [](VkInstance instance) -> result<VkSurfaceKHR> {
    auto const create_fn =
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
      reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_fn == nullptr) { return fail(errc::unsupported, "vkCreateHeadlessSurfaceEXT not available"); }

    VkHeadlessSurfaceCreateInfoEXT create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (VkResult const result = create_fn(instance, &create_info, nullptr, &surface); result != VK_SUCCESS) {
      return fail(result, "vkCreateHeadlessSurfaceEXT failed");
    }
    return surface;
  };

  ::vkexec::owned::presenter created;
  if (auto initialized = created.init(std::move(cfg_)); !initialized) { return fail(initialized); }
  return created;
}

owned::presenter::presenter(presenter &&other) noexcept
  : cfg_(std::move(other.cfg_)), ctx_(std::move(other.ctx_)), surface_(other.surface_),
    swapchain_(std::move(other.swapchain_)), depth_format_(other.depth_format_),
    framebuffers_(std::move(other.framebuffers_)), depth_(std::move(other.depth_)), render_pass_(other.render_pass_),
    frames_(std::move(other.frames_)), command_pools_(std::move(other.command_pools_)),
    command_buffers_(std::move(other.command_buffers_)), render_finished_(std::move(other.render_finished_)),
    images_in_flight_(std::move(other.images_in_flight_)), frame_index_(other.frame_index_),
    current_image_index_(other.current_image_index_), resize_required_(other.resize_required_),
    suspended_(other.suspended_), frame_open_(other.frame_open_), recording_open_(other.recording_open_),
    acquired_wait_consumed_(other.acquired_wait_consumed_), draw_sync_invalidated_(other.draw_sync_invalidated_)
{
  other.surface_ = VK_NULL_HANDLE;
  other.render_pass_ = VK_NULL_HANDLE;
  other.frame_open_ = false;
  other.recording_open_ = false;
  other.acquired_wait_consumed_ = false;
  other.draw_sync_invalidated_ = false;
}

auto owned::presenter::operator=(presenter &&other) noexcept -> presenter &
{
  if (this == &other) { return *this; }
  this->~presenter();
  new (this) presenter(std::move(other));
  return *this;
}

auto owned::presenter::init(config cfg) -> status
{
  cfg_ = std::move(cfg);
  if (cfg_.width_ == 0 || cfg_.height_ == 0) {
    return fail(errc::invalid_argument, "presenter requires a non-zero initial extent");
  }
  if (!cfg_.create_surface_) { return fail(errc::invalid_argument, "presenter requires a surface factory"); }
  if (!cfg_.create_depth_attachment_) {
    return fail(errc::invalid_argument, "presenter requires a depth attachment factory");
  }

  ctx_ = std::make_unique<::vkexec::context>(context::factory_access{},
    context::instance_only_tag{},
    scheduler_options{
      .validation_layers_ = cfg_.validation_layers_,
      .requirements_ = cfg_.requirements_,
    },
    cfg_.surface_instance_extensions_);
  auto created_surface = cfg_.create_surface_(ctx_->instance());
  if (!created_surface) { return fail(created_surface); }
  surface_ = expected_take(created_surface);
  if (surface_ == VK_NULL_HANDLE) { return fail(errc::invalid_argument, "surface factory returned a null surface"); }

  if (auto completed = ctx_->complete_for_surface(surface_); !completed) { return fail(completed); }
  if (auto swapchain = create_swapchain(); !swapchain) { return fail(swapchain); }
  if (auto pass = create_render_pass(); !pass) { return fail(pass); }
  if (auto depth = create_depth_resources(); !depth) { return fail(depth); }
  if (auto framebuffers = create_framebuffers(); !framebuffers) { return fail(framebuffers); }
  if (auto created_frames = create_frame_resources(); !created_frames) { return fail(created_frames); }
  return {};
}

owned::presenter::~presenter()
{
  if (ctx_ && ctx_->device() != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(ctx_->device());
    for (auto &sync : frames_) {
      if (sync.in_flight_ != VK_NULL_HANDLE) { vkDestroyFence(ctx_->device(), sync.in_flight_, nullptr); }
      if (sync.image_available_ != VK_NULL_HANDLE) {
        vkDestroySemaphore(ctx_->device(), sync.image_available_, nullptr);
      }
    }
    destroy_swapchain_sync();
    for (VkCommandPool pool : command_pools_) {
      if (pool != VK_NULL_HANDLE) { vkDestroyCommandPool(ctx_->device(), pool, nullptr); }
    }
    cleanup_swapchain();
    if (render_pass_ != VK_NULL_HANDLE) { vkDestroyRenderPass(ctx_->device(), render_pass_, nullptr); }
  }
  if (ctx_ && ctx_->instance() != VK_NULL_HANDLE && surface_ != VK_NULL_HANDLE) {
    vkDestroySurfaceKHR(ctx_->instance(), surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
  }
  ctx_.reset();
}

auto owned::presenter::wait_idle() -> void
{
  if (ctx_ && ctx_->device() != VK_NULL_HANDLE) { vkDeviceWaitIdle(ctx_->device()); }
}

auto owned::presenter::create_swapchain() -> status
{
  if (!swapchain_.has_value()) {
    auto outcome = try_sync_wait(factory::make_swapchain(*ctx_,
      swapchain_create_info{
        .surface_ = surface_,
        .width_ = cfg_.width_,
        .height_ = cfg_.height_,
      }));
    if (outcome.error_.has_value()) { return fail(std::move(*outcome.error_)); }
    if (outcome.stopped_ || !outcome.values_.has_value()) { return fail(errc::cancelled, "swapchain create stopped"); }
    swapchain_.emplace(detail::take_sync_value(std::move(*outcome.values_)));
  } else if (auto recreated = swapchain_->recreate(cfg_.width_, cfg_.height_); !recreated) {
    return fail(recreated);
  }
  return create_swapchain_sync();
}

auto owned::presenter::create_render_pass() -> status
{
  if (depth_format_ == VK_FORMAT_UNDEFINED) {
    auto format = pick_depth_format(ctx_->physical_device());
    if (!format) { return fail(format); }
    depth_format_ = expected_take(format);
  }

  VkAttachmentDescription const color{
    .flags = 0,
    .format = swapchain_format(),
    .samples = VK_SAMPLE_COUNT_1_BIT,
    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
    .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
  };

  bool const has_stencil = format_has_stencil(depth_format_);
  VkAttachmentDescription const depth{
    .flags = 0,
    .format = depth_format_,
    .samples = VK_SAMPLE_COUNT_1_BIT,
    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
    .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
    .stencilLoadOp = has_stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
    .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
  };

  std::array const attachments{ color, depth };

  VkAttachmentReference const color_ref{
    .attachment = color_attachment_index,
    .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
  };
  VkAttachmentReference const depth_ref{
    .attachment = depth_attachment_index,
    .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
  };

  VkSubpassDescription const subpass{
    .flags = 0,
    .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
    .inputAttachmentCount = 0,
    .pInputAttachments = nullptr,
    .colorAttachmentCount = 1,
    .pColorAttachments = &color_ref,
    .pResolveAttachments = nullptr,
    .pDepthStencilAttachment = &depth_ref,
    .preserveAttachmentCount = 0,
    .pPreserveAttachments = nullptr,
  };

  auto const attachment_stages = static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
                                 | static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT)
                                 | static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
  auto const attachment_access = static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                                 | static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

  VkSubpassDependency const dependency{
    .srcSubpass = VK_SUBPASS_EXTERNAL,
    .dstSubpass = 0,
    .srcStageMask = attachment_stages,
    .dstStageMask = attachment_stages,
    .srcAccessMask = 0,
    .dstAccessMask = attachment_access,
    .dependencyFlags = 0,
  };

  VkRenderPassCreateInfo const render_pass_info{
    .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
    .pNext = nullptr,
    .flags = 0,
    .attachmentCount = static_cast<std::uint32_t>(attachments.size()),
    .pAttachments = attachments.data(),
    .subpassCount = 1,
    .pSubpasses = &subpass,
    .dependencyCount = 1,
    .pDependencies = &dependency,
  };
  if (VkResult const result = vkCreateRenderPass(ctx_->device(), &render_pass_info, nullptr, &render_pass_);
    result != VK_SUCCESS) {
    return fail(result, "vkCreateRenderPass failed");
  }
  return {};
}

auto owned::presenter::create_depth_resources() -> status
{
  VKEXEC_TRY_ASSIGN(created, cfg_.create_depth_attachment_(*ctx_, extent(), depth_format_));
  if (created.image() == VK_NULL_HANDLE || created.view() == VK_NULL_HANDLE || created.format() != depth_format_
      || created.extent().width != extent().width || created.extent().height != extent().height) {
    return fail(errc::invalid_argument, "depth attachment does not match the presenter extent or format");
  }
  depth_ = std::move(created);
  return {};
}

auto owned::presenter::destroy_depth_resources() noexcept -> void { depth_ = {}; }

auto owned::presenter::create_framebuffers() -> status
{
  if (!swapchain_) { return fail(errc::invalid_argument, "create_framebuffers requires a swapchain"); }
  swapchain const &active_swapchain = *swapchain_;
  auto const views = active_swapchain.image_views();
  framebuffers_.resize(views.size());
  for (std::size_t index = 0; index < views.size(); ++index) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
    std::array const attachments{ views[index], depth_.view() };
    VkFramebufferCreateInfo framebuffer_info{};
    framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    framebuffer_info.renderPass = render_pass_;
    framebuffer_info.attachmentCount = framebuffer_attachment_count;
    framebuffer_info.pAttachments = attachments.data();
    framebuffer_info.width = extent().width;
    framebuffer_info.height = extent().height;
    framebuffer_info.layers = 1;
    if (VkResult const result =
          vkCreateFramebuffer(ctx_->device(), &framebuffer_info, nullptr, &framebuffers_.at(index));
      result != VK_SUCCESS) {
      return fail(result, "vkCreateFramebuffer failed");
    }
  }
  return {};
}

auto owned::presenter::create_frame_resources() -> status
{
  frames_.resize(static_cast<std::size_t>(frames));
  command_pools_.resize(static_cast<std::size_t>(frames));
  command_buffers_.resize(static_cast<std::size_t>(frames));
  for (int index = 0; index < frames; ++index) {
    auto const frame_index = static_cast<std::size_t>(index);
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (VkResult const result =
          vkCreateSemaphore(ctx_->device(), &semaphore_info, nullptr, &frames_.at(frame_index).image_available_);
      result != VK_SUCCESS) {
      return fail(result, "vkCreateSemaphore failed");
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (VkResult const result =
          vkCreateFence(ctx_->device(), &fence_info, nullptr, &frames_.at(frame_index).in_flight_);
      result != VK_SUCCESS) {
      return fail(result, "vkCreateFence failed");
    }

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = ctx_->graphics_queue_family();
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (VkResult const result =
          vkCreateCommandPool(ctx_->device(), &pool_info, nullptr, &command_pools_.at(frame_index));
      result != VK_SUCCESS) {
      return fail(result, "vkCreateCommandPool failed (graphics)");
    }
    VkCommandBufferAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = command_pools_.at(frame_index);
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if (VkResult const result =
          vkAllocateCommandBuffers(ctx_->device(), &allocate_info, &command_buffers_.at(frame_index));
      result != VK_SUCCESS) {
      return fail(result, "vkAllocateCommandBuffers failed (graphics)");
    }
  }
  return {};
}

auto owned::presenter::create_swapchain_sync() -> status
{
  if (!swapchain_) { return fail(errc::invalid_argument, "create_swapchain_sync requires a swapchain"); }
  swapchain const &active_swapchain = *swapchain_;
  destroy_swapchain_sync();

  auto const image_count = active_swapchain.images().size();
  render_finished_.resize(image_count);
  images_in_flight_.assign(image_count, VK_NULL_HANDLE);

  VkSemaphoreCreateInfo semaphore_info{};
  semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  for (VkSemaphore &render_finished : render_finished_) {
    if (VkResult const result = vkCreateSemaphore(ctx_->device(), &semaphore_info, nullptr, &render_finished);
      result != VK_SUCCESS) {
      return fail(result, "vkCreateSemaphore failed (render_finished)");
    }
  }
  return {};
}

auto owned::presenter::destroy_swapchain_sync() noexcept -> void
{
  if (ctx_ == nullptr || ctx_->device() == VK_NULL_HANDLE) {
    render_finished_.clear();
    images_in_flight_.clear();
    return;
  }
  for (VkSemaphore render_finished : render_finished_) {
    if (render_finished != VK_NULL_HANDLE) { vkDestroySemaphore(ctx_->device(), render_finished, nullptr); }
  }
  render_finished_.clear();
  images_in_flight_.clear();
}

auto owned::presenter::cleanup_swapchain() -> void
{
  destroy_swapchain_sync();
  for (VkFramebuffer framebuffer : framebuffers_) {
    if (framebuffer != VK_NULL_HANDLE) { vkDestroyFramebuffer(ctx_->device(), framebuffer, nullptr); }
  }
  framebuffers_.clear();
  destroy_depth_resources();
  swapchain_.reset();
}

}// namespace vkexec
