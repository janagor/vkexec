#include "frame.hpp"
#include "scene.hpp"

#include "../common/free_camera.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/smoke_frames.hpp"
#include "common/vulkan_requirements.hpp"
#include "glfw_presenter.hpp"
#include "load_gltf_mesh.hpp"
#include "sync_wait_helpers.hpp"

#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/result.hpp>
#include <vkexec_graphics/present.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_vma/gpu_buffer.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vkexec::examples::async_compute {
namespace {

  auto check_image_formats(vkexec::context &ctx, bool uncompressed_smoke) -> void
  {
    if (!uncompressed_smoke) {
      VkFormatProperties texture_properties{};
      vkGetPhysicalDeviceFormatProperties(ctx.physical_device(), VK_FORMAT_ASTC_5x5_SRGB_BLOCK, &texture_properties);
      constexpr VkFormatFeatureFlags texture_features =
        static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
        | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
      if ((texture_properties.optimalTilingFeatures & texture_features) != texture_features) {
        vkexec::examples::fail_check("Bonza requires sampled ASTC 5x5 sRGB textures");
      }
    }
    VkFormatProperties hdr_properties{};
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device(), hdr_format, &hdr_properties);
    constexpr VkFormatFeatureFlags hdr_features =
      static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)
      | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
      | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
    if ((hdr_properties.optimalTilingFeatures & hdr_features) != hdr_features) {
      vkexec::examples::fail_check("RGBA16F color, sampled, and storage images are required");
    }
    VkFormatProperties depth_properties{};
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device(), depth_format, &depth_properties);
    constexpr VkFormatFeatureFlags depth_features =
      static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
      | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
      | static_cast<VkFormatFeatureFlags>(VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
    if ((depth_properties.optimalTilingFeatures & depth_features) != depth_features) {
      vkexec::examples::fail_check("D32 depth attachments need linear sampled-image support");
    }
  }

  [[nodiscard]] auto parse_queue_mode(int argc, char const *const *argv) -> queue_mode
  {
    queue_mode mode = queue_mode::async;
    for (int index = 1; index < argc; ++index) {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      std::string_view const argument(argv[index]);
      if (argument == "--queues=single") {
        mode = queue_mode::single;
      } else if (argument == "--queues=async") {
        mode = queue_mode::async;
      } else if (vkexec::examples::smoke_frames::is_frame_argument(argument)
                 || vkexec::examples::smoke_frames::is_smoke_asset_argument(argument)
                 || argument == "--expect-queue=shared" || argument == "--expect-queue=dedicated") {
        continue;
      } else {
        vkexec::examples::fail_check("use --queues=single or --queues=async");
      }
    }
    return mode;
  }

  [[nodiscard]] auto choose_compute_queue(vkexec::context &ctx, queue_mode mode) -> vkexec::queue_ref
  {
    vkexec::queue_ref const dedicated = ctx.compute_queue_ref();
    if (mode == queue_mode::async && dedicated.queue_ != ctx.graphics_queue()
        && dedicated.family_ != ctx.graphics_queue_family()) {
      return dedicated;
    }
    return ctx.graphics_queue_ref();
  }

  auto print_queue_mode(vkexec::context &ctx, queue_mode requested_mode, vkexec::queue_ref compute_queue) -> void
  {
    char const *mode_name = "shared queue fallback";
    if (requested_mode == queue_mode::single) {
      mode_name = "single queue";
    } else if (compute_queue.family_ != ctx.graphics_queue_family()) {
      mode_name = "dedicated async compute";
    }
    std::cout << "graphics family: " << ctx.graphics_queue_family() << "\ncompute family: " << compute_queue.family_
              << "\nmode: " << mode_name
              << "\nWASD move, Q/E descend/ascend, right mouse drag to look; close the window to exit\n";
  }

  auto check_queue_expectations(int argc,
    char const *const *argv,
    queue_mode requested_mode,
    vkexec::context &ctx,
    vkexec::queue_ref compute_queue) -> void
  {
    bool expect_shared = false;
    bool expect_dedicated = false;
    for (int index = 1; index < argc; ++index) {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
      std::string_view const argument(argv[index]);
      expect_shared = expect_shared || argument == "--expect-queue=shared";
      expect_dedicated = expect_dedicated || argument == "--expect-queue=dedicated";
    }
    if (expect_shared && expect_dedicated) { vkexec::examples::fail_check("conflicting queue expectations"); }
    bool const shared_queue = compute_queue.family_ == ctx.graphics_queue_family();
    if (requested_mode == queue_mode::single && !shared_queue) {
      vkexec::examples::fail_check("single queue mode selected a distinct compute family");
    }
    if (expect_shared && !shared_queue) { vkexec::examples::fail_check("expected shared compute queue"); }
    if (expect_dedicated && shared_queue) { vkexec::examples::fail_check("expected dedicated compute queue"); }
  }

  // NOLINTNEXTLINE(bugprone-exception-escape)
  auto run(int argc, char const *const *argv) -> int
  {
    auto frames_to_run = vkexec::examples::smoke_frames::parse(argc, argv);
    auto requirements = vkexec::examples::vulkan_sample_requirements();
    if (!frames_to_run.uncompressed()) { requirements.features_.textureCompressionASTC_LDR = VK_TRUE; }
    requirements.features_.shaderStorageImageExtendedFormats = VK_TRUE;
    auto win = vkexec::examples::glfw_presenter::create({
      .width_ = window_width,
      .height_ = window_height,
      .title_ = "vkexec Vulkan Samples: Async Compute",
      .validation_layers_ = true,
      .requirements_ = std::move(requirements),
    });
    auto &ctx = win.ctx();
    check_image_formats(ctx, frames_to_run.uncompressed());
    queue_mode const requested_mode = parse_queue_mode(argc, argv);
    vkexec::queue_ref const compute_queue = choose_compute_queue(ctx, requested_mode);
    check_queue_expectations(argc, argv, requested_mode, ctx, compute_queue);
    print_queue_mode(ctx, requested_mode, compute_queue);

    auto scene = vkexec::examples::sync_wait_value(
      vkexec::examples::load_gltf_mesh(std::string{ VKEXEC_SAMPLE_ASSET_DIR } + "/bonza/Bonza.gltf", false));
    scene_bounds const bounds = find_bounds(scene.vertices_);
    light_data const light = make_light(bounds);
    auto allocator = vkexec::examples::make_vma_allocator(ctx);
    auto vertices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
      vkexec::vma::gpu_buffer_create_info{
        .size_ = std::as_bytes(std::span{ scene.vertices_ }).size(),
        .usage_ = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .memory_ = vkexec::vma::buffer_memory::host_visible,
      }));
    auto indices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
      vkexec::vma::gpu_buffer_create_info{
        .size_ = std::as_bytes(std::span{ scene.indices_ }).size(),
        .usage_ = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        .memory_ = vkexec::vma::buffer_memory::host_visible,
      }));
    std::memcpy(vertices.mapped().data(), scene.vertices_.data(), vertices.mapped().size());
    std::memcpy(indices.mapped().data(), scene.indices_.data(), indices.mapped().size());
    check(vertices.flush());
    check(indices.flush());

    auto const material_sampler = vkexec::examples::make_sampler(ctx.device());
    auto const bloom_sampler = vkexec::examples::make_sampler(ctx.device(), VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    std::filesystem::path const asset_dir{ VKEXEC_SAMPLE_ASSET_DIR };
    std::vector<vkexec::examples::ktx_texture> textures;
    textures.reserve(scene.base_color_textures_.size());
    for (std::string const &texture_path : scene.base_color_textures_) {
      if (texture_path.empty()) { vkexec::examples::fail_check("Bonza material has no base-color texture"); }
      textures.push_back(vkexec::examples::load_ktx_texture(
        ctx, allocator, asset_dir / "bonza" / texture_path, frames_to_run.uncompressed()));
    }
    auto uploads = stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
                   | vkexec::custom_pass([&ctx, &textures](VkCommandBuffer cmd) -> void {
                       for (auto const &texture : textures) {
                         vkexec::examples::record_ktx_texture_upload(ctx, cmd, texture);
                       }
                     });
    vkexec::examples::sync_wait_graph(std::move(uploads));
    std::filesystem::path const shader_dir{ VKEXEC_SAMPLE_SHADER_DIR };
    auto compute = make_compute_pipelines(ctx, shader_dir);
    std::vector<frame_resources> frames;
    frame_executions in_flight{};
    rebuild_frames(win,
      frames,
      in_flight,
      &frames_to_run,
      allocator,
      shader_dir,
      textures,
      material_sampler,
      bloom_sampler,
      compute,
      light);
    vkexec::examples::free_camera camera{
      { bounds.center_.at(0),
        bounds.center_.at(1) + (bounds.radius_ * camera_height_scale),
        bounds.center_.at(2) + (bounds.radius_ * camera_distance_scale) },
      { 0.0F, 0.0F, 0.0F, 1.0F },
      bounds.radius_ * camera_speed_scale,
      bounds.radius_ * camera_far_scale,
    };
    std::size_t frame_index = 0;
    while (!win.should_close() && frames_to_run.should_continue()) {
      win.poll_events();
      if (!frames_to_run.automated()) { camera.update(win.native_window()); }
      VkExtent2D const window_extent = win.target().extent();
      if (window_extent.width == 0 || window_extent.height == 0) { continue; }
      VkExtent2D const wanted_extent = scaled_extent(window_extent);
      if (frames.front().hdr_.extent().width != wanted_extent.width
          || frames.front().hdr_.extent().height != wanted_extent.height) {
        rebuild_frames(win,
          frames,
          in_flight,
          &frames_to_run,
          allocator,
          shader_dir,
          textures,
          material_sampler,
          bloom_sampler,
          compute,
          light);
      }
      if (in_flight.at(frame_index)) {
        in_flight.at(frame_index)->wait();
        frames_to_run.complete();
        in_flight.at(frame_index).reset();
      }
      auto acquired = win.target().acquire_frame();
      if (!acquired) { vkexec::examples::abort_with_error(acquired.error()); }
      if (!acquired->has_value()) { continue; }
      vkexec::acquired_frame const present_frame = **acquired;
      frame_resources &frame = frames.at(frame_index);
      vkexec::examples::camera_data const camera_uniform = camera.data(frame.hdr_.extent());
      std::memcpy(frame.camera_buffer_.mapped().data(), &camera_uniform, sizeof(camera_uniform));
      check(frame.camera_buffer_.flush());
      in_flight.at(frame_index) = start_frame(
        ctx, frame, scene, vertices.handle(), indices.handle(), present_frame, win, requested_mode, compute_queue);
      frames_to_run.schedule();
      frame.initialized_ = true;
      frame_index = (frame_index + 1) % frames_in_flight;
    }
    drain_frames(in_flight, &frames_to_run);
    win.wait_idle();
    for (frame_resources &frame : frames) { destroy_frame(ctx, frame); }
    frames_to_run.verify_complete();
    return 0;
  }

}// namespace
}// namespace vkexec::examples::async_compute

auto main(int argc, char const *const *argv) -> int
{
  return vkexec::examples::run_example(
    [argc, argv]() -> int { return vkexec::examples::async_compute::run(argc, argv); });
}
