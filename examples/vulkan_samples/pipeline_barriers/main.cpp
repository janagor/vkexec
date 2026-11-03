#include "../common/free_camera.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/shader_loader.hpp"
#include "common/smoke_frames.hpp"
#include "common/vulkan_requirements.hpp"
#include "glfw_presenter.hpp"
#include "load_gltf_mesh.hpp"
#include "sync_wait_helpers.hpp"

#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/context.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec_features/feature.hpp>
#include <vkexec_features/shader_demote_to_helper_invocation.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_vma/allocator.hpp>
#include <vkexec_vma/gpu_buffer.hpp>
#include <vkexec_vma/offscreen_target.hpp>

#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr std::uint32_t lighting_vertices = 3;
constexpr std::size_t frames_in_flight = 2;
constexpr std::uint32_t gbuffer_color_count = 2;
constexpr VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
constexpr std::array<float, 3> camera_initial_position{ -705.01001F, 195.20282F, -119.932266F };
constexpr std::array<float, 4> camera_initial_rotation{ -0.004728F, -0.775409F, -0.005807F, 0.631416F };
constexpr float camera_speed = 250.0F;
enum class barrier_mode : std::uint8_t { fragment, conservative };

struct frame_resources
{
  vkexec::vma::offscreen_target target_;
  vkexec::vma::gpu_buffer camera_buffer_;
  std::vector<vkexec::owned::graphics_pipeline> geometry_;
  vkexec::owned::graphics_pipeline lighting_;
  bool initialized_{ false };
};

using vkexec::examples::camera_data;
using vkexec::examples::free_camera;
using vkexec::examples::sampler_owner;

auto make_frame_resources(vkexec::examples::glfw_presenter &win,
  vkexec::vma::allocator &allocator,
  std::filesystem::path const &shader_dir,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  vkexec::vma::gpu_buffer camera_buffer,
  VkSampler sampler,
  bool albedo_only) -> frame_resources
{
  auto target_result = vkexec::vma::offscreen_target::create(win.ctx(),
    allocator,
    vkexec::vma::offscreen_target_config{
      .extent_ = win.target().extent(),
      .color_formats_ = { color_format, color_format },
      .depth_format_ = depth_format,
      .sample_depth_ = true,
    });
  if (!target_result) { vkexec::examples::abort_with_error(target_result.error()); }
  auto target = std::move(*target_result);

  vkexec::graphics_pipeline_config geometry_config{};
  geometry_config.depth_test_ = true;
  geometry_config.use_mesh_vertices_ = true;
  geometry_config.color_attachment_count_ = gbuffer_color_count;
  auto const geometry_vertex_shader = vkexec::examples::load_spirv(shader_dir / "geometry.vert.spv");
  auto const geometry_fragment_shader = vkexec::examples::load_spirv(shader_dir / "geometry.frag.spv");
  std::vector<vkexec::owned::graphics_pipeline> geometry;
  geometry.reserve(textures.size());
  for (vkexec::examples::ktx_texture const &texture : textures) {
    auto material_resources = vkexec::bindings(
      vkexec::resource_binding{ .slot_ = 0, .resource_ = vkexec::sampled_image_resource(texture.view_.handle()) },
      vkexec::resource_binding{ .slot_ = 1, .resource_ = vkexec::sampler_resource(sampler) },
      vkexec::resource_binding{
        .slot_ = 2, .resource_ = vkexec::buffer_resource(camera_buffer.handle(), sizeof(camera_data)) });
    geometry.push_back(vkexec::examples::sync_wait_value(vkexec::factory::make_graphics_pipeline(win.ctx(),
      target.render_pass(),
      geometry_config,
      geometry_vertex_shader,
      geometry_fragment_shader,
      std::move(material_resources))));
  }

  auto resources = vkexec::bindings(
    vkexec::resource_binding{ .slot_ = 0, .resource_ = vkexec::sampled_image_resource(target.color_view(0)) },
    vkexec::resource_binding{ .slot_ = 1, .resource_ = vkexec::sampled_image_resource(target.color_view(1)) },
    vkexec::resource_binding{ .slot_ = 2, .resource_ = vkexec::sampled_image_resource(target.depth_view()) },
    vkexec::resource_binding{ .slot_ = 3, .resource_ = vkexec::sampler_resource(sampler) });
  auto lighting = vkexec::examples::sync_wait_value(vkexec::factory::make_graphics_pipeline(win.ctx(),
    win.render_pass(),
    vkexec::graphics_pipeline_config{},
    vkexec::examples::load_spirv(shader_dir / "lighting.vert.spv"),
    vkexec::examples::load_spirv(shader_dir / (albedo_only ? "albedo.frag.spv" : "lighting.frag.spv")),
    std::move(resources)));
  return frame_resources{ .target_ = std::move(target),
    .camera_buffer_ = std::move(camera_buffer),
    .geometry_ = std::move(geometry),
    .lighting_ = std::move(lighting) };
}

auto transition_image(vkexec::context &ctx,
  VkCommandBuffer cmd,
  VkImage image,
  VkImageAspectFlags aspect,
  VkImageLayout old_layout,
  VkImageLayout new_layout,
  VkPipelineStageFlags2 source_stage,
  VkPipelineStageFlags2 destination_stage,
  VkAccessFlags2 source_access,
  VkAccessFlags2 destination_access) -> void
{
  auto barrier = vkexec::image_barrier(ctx,
    cmd,
    vkexec::image_barrier_params{
      .image_ = image,
      .range_ = { .aspectMask = aspect, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1 },
      .old_layout_ = old_layout,
      .new_layout_ = new_layout,
      .src_stage_ = source_stage,
      .dst_stage_ = destination_stage,
      .src_access_ = source_access,
      .dst_access_ = destination_access,
    });
  if (!barrier) { vkexec::examples::abort_with_error(barrier.error()); }
}

auto prepare_geometry(vkexec::context &ctx, VkCommandBuffer cmd, frame_resources const &frame) -> void
{
  VkImageLayout const old_layout =
    frame.initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
  VkPipelineStageFlags2 const source_stage =
    frame.initialized_ ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 const source_access = frame.initialized_ ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
  for (std::size_t index = 0; index < gbuffer_color_count; ++index) {
    transition_image(ctx,
      cmd,
      frame.target_.color_image(index),
      VK_IMAGE_ASPECT_COLOR_BIT,
      old_layout,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      source_stage,
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      source_access,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
  }
  transition_image(ctx,
    cmd,
    frame.target_.depth_image(),
    VK_IMAGE_ASPECT_DEPTH_BIT,
    old_layout,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    source_stage,
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    source_access,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
}

auto finish_geometry(vkexec::context &ctx, VkCommandBuffer cmd, frame_resources const &frame, barrier_mode mode) -> void
{
  VkPipelineStageFlags2 const color_source = mode == barrier_mode::fragment
                                               ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                                               : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkPipelineStageFlags2 const depth_source =
    mode == barrier_mode::fragment
      ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
      : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkPipelineStageFlags2 const destination =
    mode == barrier_mode::fragment ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  for (std::size_t index = 0; index < gbuffer_color_count; ++index) {
    transition_image(ctx,
      cmd,
      frame.target_.color_image(index),
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      color_source,
      destination,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
  }
  transition_image(ctx,
    cmd,
    frame.target_.depth_image(),
    VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    depth_source,
    destination,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

auto record_frame(vkexec::context &ctx,
  vkexec::frame const &present_frame,
  vkexec::examples::glfw_presenter &win,
  frame_resources &resources,
  vkexec::examples::gltf_mesh_data const &scene_data,
  VkBuffer vertex_buffer,
  VkBuffer index_buffer,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  bool upload_textures,
  barrier_mode mode) -> void
{
  VkCommandBuffer cmd = present_frame.command_buffer_;
  if (upload_textures) {
    for (vkexec::examples::ktx_texture const &texture : textures) {
      vkexec::examples::record_ktx_texture_upload(ctx, cmd, texture);
    }
  }
  prepare_geometry(ctx, cmd, resources);
  auto const clears = resources.target_.clear_values();
  VkRenderPassBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  begin.renderPass = resources.target_.render_pass();
  begin.framebuffer = resources.target_.framebuffer();
  begin.renderArea = VkRect2D{ .offset = VkOffset2D{ .x = 0, .y = 0 }, .extent = resources.target_.extent() };
  begin.clearValueCount = static_cast<std::uint32_t>(clears.size());
  begin.pClearValues = clears.data();
  vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
  for (vkexec::examples::gltf_mesh_data::primitive_draw const &draw : scene_data.draws_) {
    if (draw.material_index_ < 0 || std::cmp_greater_equal(draw.material_index_, resources.geometry_.size())) {
      vkexec::examples::fail_check("Sponza primitive has no base-color material");
    }
    resources.geometry_.at(static_cast<std::size_t>(draw.material_index_))
      .record_draw(cmd,
        resources.target_.extent(),
        vkexec::mesh_draw{
          .vertex_buffer_ = vertex_buffer,
          .index_buffer_ = index_buffer,
          .index_count_ = draw.index_count_,
          .first_index_ = draw.first_index_,
        });
  }
  vkCmdEndRenderPass(cmd);
  finish_geometry(ctx, cmd, resources, mode);
  resources.initialized_ = true;
  resources.lighting_.record_pass(
    cmd, win.render_pass(), present_frame.framebuffer_, present_frame.extent_, lighting_vertices);
}

auto parse_mode(int argc, char const *const *argv) -> barrier_mode
{
  barrier_mode mode = barrier_mode::fragment;
  for (int index = 1; index < argc; ++index) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::string_view const argument(argv[index]);
    if (argument == "--barrier=conservative") {
      mode = barrier_mode::conservative;
    } else if (argument != "--barrier=fragment" && argument != "--view=albedo"
               && !vkexec::examples::smoke_frames::is_frame_argument(argument)
               && !vkexec::examples::smoke_frames::is_smoke_asset_argument(argument)) {
      vkexec::examples::fail_check("use --barrier=fragment, --barrier=conservative, or --view=albedo");
    }
  }
  return mode;
}

template<class RebuildFrames>
auto present_frames(vkexec::examples::glfw_presenter &win,
  vkexec::examples::smoke_frames &smoke,
  std::vector<frame_resources> &frames,
  RebuildFrames &rebuild_frames,
  free_camera &camera,
  vkexec::examples::gltf_mesh_data const &scene_data,
  VkBuffer vertex_buffer,
  VkBuffer index_buffer,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  barrier_mode mode) -> void
{
  std::size_t frame_index = 0;
  bool upload_textures = true;
  while (!win.should_close() && smoke.should_continue()) {
    win.poll_events();
    if (!smoke.automated()) { camera.update(win.native_window()); }
    if (frames.front().target_.extent().width != win.target().extent().width
        || frames.front().target_.extent().height != win.target().extent().height) {
      rebuild_frames();
    }
    auto begun = win.begin_frame();
    if (!begun) { vkexec::examples::abort_with_error(begun.error()); }
    if (!begun->has_value()) { continue; }
    vkexec::frame const present_frame = begun->value_or(vkexec::frame{});
    camera_data const camera_uniform = camera.data(present_frame.extent_);
    auto &camera_buffer = frames.at(frame_index).camera_buffer_;
    std::memcpy(camera_buffer.mapped().data(), &camera_uniform, sizeof(camera_uniform));
    if (auto flushed = camera_buffer.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
    record_frame(win.ctx(),
      present_frame,
      win,
      frames.at(frame_index),
      scene_data,
      vertex_buffer,
      index_buffer,
      textures,
      upload_textures,
      mode);
    upload_textures = false;
    auto ended = win.end_frame(present_frame);
    if (!ended) { vkexec::examples::abort_with_error(ended.error()); }
    smoke.schedule();
    frame_index = (frame_index + 1) % frames_in_flight;
  }
}

// NOLINTNEXTLINE(bugprone-exception-escape)
auto run(int argc, char const *const *argv) -> int
{
  auto smoke = vkexec::examples::smoke_frames::parse(argc, argv);
  barrier_mode const mode = parse_mode(argc, argv);
  bool albedo_only = false;
  for (int index = 1; index < argc; ++index) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    albedo_only = albedo_only || std::string_view(argv[index]) == "--view=albedo";
  }
  auto requirements = vkexec::examples::vulkan_sample_requirements();
  if (!smoke.uncompressed()) { requirements.features_.textureCompressionASTC_LDR = VK_TRUE; }
  vkexec::feat::configure<vkexec::feat::shader_demote_to_helper_invocation>(requirements);
  auto win = vkexec::examples::glfw_presenter::create({
    .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec Vulkan Samples: Pipeline Barriers",
    .validation_layers_ = true,
    .requirements_ = std::move(requirements),
  });
  auto &ctx = win.ctx();
  if (!smoke.uncompressed()) {
    VkFormatProperties texture_format_properties{};
    vkGetPhysicalDeviceFormatProperties(
      ctx.physical_device(), VK_FORMAT_ASTC_8x8_SRGB_BLOCK, &texture_format_properties);
    constexpr VkFormatFeatureFlags texture_format_features =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((texture_format_properties.optimalTilingFeatures & texture_format_features) != texture_format_features) {
      vkexec::examples::fail_check("Sponza requires sampled ASTC 8x8 sRGB textures on this device");
    }
  }
  auto scene_data = vkexec::examples::sync_wait_value(
    vkexec::examples::load_gltf_mesh(std::string{ VKEXEC_SAMPLE_ASSET_DIR } + "/sponza/Sponza01.gltf", false));
  auto allocator = vkexec::examples::make_vma_allocator(ctx);
  auto vertices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
    vkexec::vma::gpu_buffer_create_info{
      .size_ = std::as_bytes(std::span{ scene_data.vertices_ }).size(),
      .usage_ = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
      .memory_ = vkexec::vma::buffer_memory::host_visible,
    }));
  auto indices = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
    vkexec::vma::gpu_buffer_create_info{
      .size_ = std::as_bytes(std::span{ scene_data.indices_ }).size(),
      .usage_ = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
      .memory_ = vkexec::vma::buffer_memory::host_visible,
    }));
  std::memcpy(vertices.mapped().data(), scene_data.vertices_.data(), vertices.mapped().size());
  std::memcpy(indices.mapped().data(), scene_data.indices_.data(), indices.mapped().size());
  if (auto flushed = vertices.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
  if (auto flushed = indices.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
  sampler_owner const sampler = vkexec::examples::make_sampler(ctx.device());
  std::filesystem::path const asset_dir{ VKEXEC_SAMPLE_ASSET_DIR };
  std::vector<vkexec::examples::ktx_texture> textures;
  textures.reserve(scene_data.base_color_textures_.size());
  for (std::string const &texture_path : scene_data.base_color_textures_) {
    if (texture_path.empty()) { vkexec::examples::fail_check("Sponza material is missing a base-color texture"); }
    textures.push_back(
      vkexec::examples::load_ktx_texture(ctx, allocator, asset_dir / "sponza" / texture_path, smoke.uncompressed()));
  }
  std::filesystem::path const shader_dir{ VKEXEC_SAMPLE_SHADER_DIR };
  std::vector<frame_resources> frames;
  auto rebuild_frames = [&]() -> void {
    win.wait_idle();
    frames.clear();
    frames.reserve(frames_in_flight);
    for (std::size_t index = 0; index < frames_in_flight; ++index) {
      auto camera_buffer = vkexec::examples::sync_wait_value(vkexec::vma::factory::make_gpu_buffer(allocator,
        vkexec::vma::gpu_buffer_create_info{
          .size_ = sizeof(camera_data),
          .usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          .memory_ = vkexec::vma::buffer_memory::host_visible,
        }));
      frames.push_back(make_frame_resources(
        win, allocator, shader_dir, textures, std::move(camera_buffer), sampler.handle_, albedo_only));
    }
  };
  rebuild_frames();

  free_camera camera{ camera_initial_position, camera_initial_rotation, camera_speed };
  std::cout << "Pipeline Barriers: " << (mode == barrier_mode::fragment ? "fragment" : "conservative")
            << " synchronization; " << (albedo_only ? "albedo view" : "lit view")
            << "; WASD move, Q/E descend/ascend, right mouse drag to look; close the window to exit\n";
  present_frames(
    win, smoke, frames, rebuild_frames, camera, scene_data, vertices.handle(), indices.handle(), textures, mode);
  win.wait_idle();
  smoke.mark_all_drained();
  smoke.verify_complete();
  return 0;
}
}// namespace

auto main(int argc, char const *const *argv) -> int
{
  return vkexec::examples::run_example([argc, argv]() -> int { return run(argc, argv); });
}
