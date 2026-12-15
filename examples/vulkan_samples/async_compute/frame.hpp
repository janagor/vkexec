#ifndef VKEXEC_EXAMPLES_ASYNC_COMPUTE_FRAME_HPP
#define VKEXEC_EXAMPLES_ASYNC_COMPUTE_FRAME_HPP

#include "scene.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace vkexec::examples::async_compute {

enum class queue_mode : std::uint8_t { single, async };
enum class frame_phase : std::uint8_t { graphics, compute, composite, all };

struct frame_execution
{
  frame_execution() = default;
  virtual ~frame_execution() = default;
  frame_execution(frame_execution const &) = delete;
  auto operator=(frame_execution const &) -> frame_execution & = delete;
  frame_execution(frame_execution &&) = delete;
  auto operator=(frame_execution &&) -> frame_execution & = delete;
  virtual auto wait() -> void = 0;
};

using frame_executions = std::array<std::unique_ptr<frame_execution>, frames_in_flight>;

[[nodiscard]] auto record_commands(vkexec::context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::examples::swapchain_image present_frame,
  vkexec::examples::glfw_window &win,
  VkCommandBuffer cmd,
  frame_phase phase,
  bool transfer,
  std::uint32_t graphics_family,
  std::uint32_t compute_family) -> vkexec::status;

auto drain_frames(frame_executions &in_flight, vkexec::examples::smoke_frames *smoke = nullptr) -> void;

auto rebuild_frames(vkexec::examples::glfw_window &win,
  std::vector<frame_resources> &frames,
  frame_executions &in_flight,
  vkexec::examples::smoke_frames *smoke,
  vkexec::vma::allocator &allocator,
  std::filesystem::path const &shader_dir,
  std::vector<vkexec::examples::ktx_texture> const &textures,
  vkexec::examples::sampler_owner const &material_sampler,
  vkexec::examples::sampler_owner const &bloom_sampler,
  compute_pipelines const &compute,
  light_data const &light) -> void;

[[nodiscard]] auto start_frame(vkexec::context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::examples::swapchain_image present_frame,
  vkexec::examples::glfw_window &win,
  queue_mode mode,
  vkexec::queue_ref compute_queue) -> std::unique_ptr<frame_execution>;

}// namespace vkexec::examples::async_compute

#endif
