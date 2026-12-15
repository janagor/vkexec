#include "../common/free_camera.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/offscreen_target.hpp"
#include "common/shader_loader.hpp"
#include "common/smoke_frames.hpp"
#include "glfw_window.hpp"
#include "graphics_pipeline.hpp"
#include "load_gltf_mesh.hpp"
#include "sync_wait_helpers.hpp"
#include <stdexec/execution.hpp>
#include <vkexec/pass.hpp>

#include <vkexec/barrier.hpp>
#include <vkexec/barrier_params.hpp>
#include <vkexec/context.hpp>
#include <vkexec/resource_table.hpp>
#include <vkexec_vma/allocator.hpp>
#include <vkexec_vma/gpu_buffer.hpp>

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
  vkexec::examples::offscreen_target target_;
  vkexec::vma::gpu_buffer camera_buffer_;
  std::vector<vkexec::examples::graphics_pipeline> geometry_;
  vkexec::examples::graphics_pipeline lighting_;
  bool initialized_{ false };
};

using vkexec::examples::camera_data;
using vkexec::examples::free_camera;
using vkexec::examples::sampler_owner;

auto make_frame_resources(vkexec::examples::glfw_window &win,
  vkexec::vma::allocator &allocator,
  std::filesystem::path const &shader_dir,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  vkexec::vma::gpu_buffer camera_buffer,
  VkSampler sampler,
  bool albedo_only) -> frame_resources
{
  auto target_result = vkexec::examples::offscreen_target::create(win.ctx(),
    allocator,
    vkexec::examples::offscreen_target_config{
      .extent_ = win.extent(),
      .color_formats_ = { color_format, color_format },
      .depth_format_ = depth_format,
      .sample_depth_ = true,
    });
  if (!target_result) { vkexec::examples::abort_with_error(target_result.error()); }
  auto target = std::move(*target_result);

  vkexec::examples::pipeline_settings geometry_config{};
  geometry_config.depth_test_ = true;
  geometry_config.mesh_vertices_ = true;
  geometry_config.color_attachments_ = gbuffer_color_count;
  auto const geometry_vertex_shader = vkexec::examples::load_spirv(shader_dir / "geometry.vert.spv");
  auto const geometry_fragment_shader = vkexec::examples::load_spirv(shader_dir / "geometry.frag.spv");
  std::vector<vkexec::examples::graphics_pipeline> geometry;
  geometry.reserve(textures.size());
  for (vkexec::examples::ktx_texture const &texture : textures) {
    auto material_resources = vkexec::bindings(
      vkexec::resource_binding{ .slot_ = 0, .resource_ = vkexec::sampled_image_resource(texture.view_.handle()) },
      vkexec::resource_binding{ .slot_ = 1, .resource_ = vkexec::sampler_resource(sampler) },
      vkexec::resource_binding{
        .slot_ = 2, .resource_ = vkexec::buffer_resource(camera_buffer.handle(), sizeof(camera_data)) });
    geometry.emplace_back(win.ctx().device(),
      target.render_pass(),
      geometry_config,
      geometry_vertex_shader,
      geometry_fragment_shader,
      material_resources);
  }

  auto resources = vkexec::bindings(
    vkexec::resource_binding{ .slot_ = 0, .resource_ = vkexec::sampled_image_resource(target.color_view(0)) },
    vkexec::resource_binding{ .slot_ = 1, .resource_ = vkexec::sampled_image_resource(target.color_view(1)) },
    vkexec::resource_binding{ .slot_ = 2, .resource_ = vkexec::sampled_image_resource(target.depth_view()) },
    vkexec::resource_binding{ .slot_ = 3, .resource_ = vkexec::sampler_resource(sampler) });
  vkexec::examples::graphics_pipeline lighting(win.ctx().device(),
    win.render_pass(),
    vkexec::examples::pipeline_settings{},
    vkexec::examples::load_spirv(shader_dir / "lighting.vert.spv"),
    vkexec::examples::load_spirv(shader_dir / (albedo_only ? "albedo.frag.spv" : "lighting.frag.spv")),
    resources);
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
  VkPipelineStageFlags source_stage,
  VkPipelineStageFlags destination_stage,
  VkAccessFlags source_access,
  VkAccessFlags destination_access) -> void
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
  VkPipelineStageFlags const source_stage = frame.initialized_ ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0;
  VkAccessFlags const source_access = frame.initialized_ ? VK_ACCESS_SHADER_READ_BIT : 0;
  for (std::size_t index = 0; index < gbuffer_color_count; ++index) {
    transition_image(ctx,
      cmd,
      frame.target_.color_image(index),
      VK_IMAGE_ASPECT_COLOR_BIT,
      old_layout,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      source_stage,
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      source_access,
      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  }
  transition_image(ctx,
    cmd,
    frame.target_.depth_image(),
    VK_IMAGE_ASPECT_DEPTH_BIT,
    old_layout,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    source_stage,
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
    source_access,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
}

auto finish_geometry(vkexec::context &ctx, VkCommandBuffer cmd, frame_resources const &frame, barrier_mode mode) -> void
{
  VkPipelineStageFlags const color_source =
    mode == barrier_mode::fragment ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkPipelineStageFlags const depth_source =
    mode == barrier_mode::fragment
      ? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
      : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkPipelineStageFlags const destination =
    mode == barrier_mode::fragment ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  for (std::size_t index = 0; index < gbuffer_color_count; ++index) {
    transition_image(ctx,
      cmd,
      frame.target_.color_image(index),
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      color_source,
      destination,
      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  }
  transition_image(ctx,
    cmd,
    frame.target_.depth_image(),
    VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    depth_source,
    destination,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_SHADER_READ_BIT);
}

auto record_frame(vkexec::context &ctx,
  VkCommandBuffer cmd,
  vkexec::examples::swapchain_image const &present_frame,
  vkexec::examples::glfw_window &win,
  frame_resources &resources,
  vkexec::examples::gltf_mesh_data const &scene_data,
  VkBuffer vertex_buffer,
  VkBuffer index_buffer,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  bool upload_textures,
  barrier_mode mode) -> void
{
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
    auto const &pipeline = resources.geometry_.at(static_cast<std::size_t>(draw.material_index_));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.handle());
    VkDescriptorSet const descriptors = pipeline.descriptors();
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout(), 0, 1, &descriptors, 0, nullptr);
    vkexec::examples::set_viewport(cmd, resources.target_.extent());
    VkDeviceSize const offset{};
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
    vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, draw.index_count_, 1, draw.first_index_, 0, 0);
  }
  vkCmdEndRenderPass(cmd);
  finish_geometry(ctx, cmd, resources, mode);
  resources.initialized_ = true;
  auto const &lighting = resources.lighting_;
  VkClearColorValue const clear{ .float32 = { 0.08F, 0.09F, 0.12F, 1.0F } };
  vkexec::examples::begin_color_pass(cmd, win.render_pass(), present_frame.framebuffer_, present_frame.extent_, clear);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lighting.handle());
  VkDescriptorSet const descriptors = lighting.descriptors();
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lighting.layout(), 0, 1, &descriptors, 0, nullptr);
  vkexec::examples::set_viewport(cmd, present_frame.extent_);
  vkCmdDraw(cmd, lighting_vertices, 1, 0, 0);
  vkCmdEndRenderPass(cmd);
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
auto present_frames(vkexec::examples::glfw_window &win,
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
    if (frames.front().target_.extent().width != win.extent().width
        || frames.front().target_.extent().height != win.extent().height) {
      rebuild_frames();
    }
    auto const image = win.acquire();
    if (!image) { continue; }
    auto const &present_frame = *image;
    camera_data const camera_uniform = camera.data(present_frame.extent_);
    auto &camera_buffer = frames.at(frame_index).camera_buffer_;
    std::memcpy(camera_buffer.mapped().data(), &camera_uniform, sizeof(camera_uniform));
    if (auto flushed = camera_buffer.flush(); !flushed) { vkexec::examples::abort_with_error(flushed.error()); }
    auto &ctx = win.ctx();
    auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
                | vkexec::record([&](VkCommandBuffer cmd) -> void {
                    record_frame(ctx,
                      cmd,
                      present_frame,
                      win,
                      frames.at(frame_index),
                      scene_data,
                      vertex_buffer,
                      index_buffer,
                      textures,
                      upload_textures,
                      mode);
                  });
    vkexec::examples::sync_wait_graph(std::move(work));
    upload_textures = false;
    win.present(present_frame);
    smoke.complete_synchronous();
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
  VkPhysicalDeviceFeatures features{};
  features.textureCompressionASTC_LDR = smoke.uncompressed() ? VK_FALSE : VK_TRUE;
  vkexec::examples::glfw_window win({
    .width_ = window_width,
    .height_ = window_height,
    .title_ = "vkexec Vulkan Samples: Pipeline Barriers",
    .validation_layers_ = true,
    .shader_demote_ = true,
    .features_ = features,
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
