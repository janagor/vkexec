#include "frame.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/smoke_frames.hpp"
#include "glfw_window.hpp"
#include "load_gltf_mesh.hpp"
#include "scene.hpp"
#include "sync_wait_helpers.hpp"
#include <cstdint>
#include <filesystem>
#include <vkexec/context.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec_vma/allocator.hpp>


#include <vkexec/pass.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace vkexec::examples::async_compute {
namespace {

  struct separated_frame final : frame_execution
  {
    vkexec::context *ctx_;
    VkFence fence_{ VK_NULL_HANDLE };
    std::vector<VkCommandBuffer> commands_;

    explicit separated_frame(vkexec::context &ctx) : ctx_(&ctx)
    {
      VkFenceCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (auto result = vkCreateFence(ctx_->device(), &info, nullptr, &fence_); result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::make_vk_error(result, "create composite submission fence"));
      }
    }

    separated_frame(separated_frame const &) = delete;
    auto operator=(separated_frame const &) -> separated_frame & = delete;
    separated_frame(separated_frame &&) = delete;
    auto operator=(separated_frame &&) -> separated_frame & = delete;

    ~separated_frame() override
    {
      if (!commands_.empty()) { wait(); }
      vkDestroyFence(ctx_->device(), fence_, nullptr);
    }

    auto wait() -> void override
    {
      if (commands_.empty()) { return; }
      auto const result = vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);
      if (result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::make_vk_error(result, "wait for composite submission"));
      }
      for (VkCommandBuffer command : commands_) { ctx_->free_command_buffer(command); }
      commands_.clear();
    }
  };

  auto render_frame(vkexec::context &ctx,
    frame_resources const &frame,
    vkexec::examples::gltf_mesh_data const &scene,
    VkBuffer vertices,
    VkBuffer indices,
    vkexec::examples::swapchain_image present_frame,
    vkexec::examples::glfw_window &win) -> void
  {
    auto work = stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
                | vkexec::record([&](VkCommandBuffer cmd) -> void {
                    check(record_commands(ctx,
                      frame,
                      scene,
                      vertices,
                      indices,
                      present_frame,
                      win,
                      cmd,
                      frame_phase::all,
                      false,
                      VK_QUEUE_FAMILY_IGNORED,
                      VK_QUEUE_FAMILY_IGNORED));
                  });
    vkexec::examples::sync_wait_graph(std::move(work));
    win.present(present_frame);
  }

  struct command_list
  {
    vkexec::context *ctx_{ nullptr };
    std::vector<VkCommandBuffer> commands_;

    explicit command_list(vkexec::context &ctx) : ctx_(&ctx) {}
    command_list(command_list const &) = delete;
    auto operator=(command_list const &) -> command_list & = delete;
    command_list(command_list &&) = delete;
    auto operator=(command_list &&) -> command_list & = delete;
    ~command_list()
    {
      if (ctx_ == nullptr) { return; }
      for (VkCommandBuffer command : commands_) {
        (void)vkResetCommandBuffer(command, 0);
        ctx_->free_command_buffer(command);
      }
    }

    auto begin(vkexec::queue_ref queue) -> VkCommandBuffer
    {
      auto allocated = ctx_->allocate_command_buffer(queue);
      if (!allocated) { vkexec::examples::abort_with_error(allocated.error()); }
      VkCommandBuffer command = vkexec::expected_take(allocated);
      commands_.push_back(command);
      VkCommandBufferBeginInfo info{};
      info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      if (vkBeginCommandBuffer(command, &info) != VK_SUCCESS) {
        vkexec::examples::fail_check("vkBeginCommandBuffer failed");
      }
      return command;
    }

    static auto end(VkCommandBuffer command) -> void
    {
      if (vkEndCommandBuffer(command) != VK_SUCCESS) { vkexec::examples::fail_check("vkEndCommandBuffer failed"); }
    }

    auto release() -> std::vector<VkCommandBuffer>
    {
      ctx_ = nullptr;
      return std::move(commands_);
    }
  };

  auto submit_or_idle(vkexec::context &ctx, vkexec::status const &result) -> void
  {
    if (!result) {
      (void)vkDeviceWaitIdle(ctx.device());
      check(result);
    }
  }

  auto submit_separated(vkexec::context &ctx,
    frame_resources const &frame,
    vkexec::examples::gltf_mesh_data const &scene,
    VkBuffer vertices,
    VkBuffer indices,
    vkexec::examples::swapchain_image present_frame,
    vkexec::examples::glfw_window &win,
    vkexec::queue_ref compute_queue) -> std::unique_ptr<frame_execution>
  {
    bool const transfer = compute_queue.family_ != ctx.graphics_queue_family();
    auto const graphics_family = ctx.graphics_queue_family();
    auto const compute_family = compute_queue.family_;
    command_list commands{ ctx };
    VkCommandBuffer graphics = commands.begin(ctx.graphics_queue_ref());
    check(record_commands(ctx,
      frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      graphics,
      frame_phase::graphics,
      transfer,
      graphics_family,
      compute_family));
    commands.end(graphics);
    VkCommandBuffer compute = commands.begin(compute_queue);
    check(record_commands(ctx,
      frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      compute,
      frame_phase::compute,
      transfer,
      graphics_family,
      compute_family));
    commands.end(compute);
    VkCommandBuffer composite = commands.begin(ctx.graphics_queue_ref());
    check(record_commands(ctx,
      frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      composite,
      frame_phase::composite,
      transfer,
      graphics_family,
      compute_family));
    commands.end(composite);

    auto execution = std::make_unique<separated_frame>(ctx);
    std::array<VkCommandBuffer, 1> graphics_commands{ graphics };
    std::array<vkexec::semaphore_submit, 1> graphics_signals{ vkexec::semaphore_submit{
      .semaphore_ = frame.graphics_done_ } };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{
        .command_buffers_ = graphics_commands, .signals_ = graphics_signals, .queue_ = ctx.graphics_queue() }));

    // Ownership transfers use barriers without maintenance8's all-stages flag.
    // Wait for ALL_COMMANDS so the acquire operation is in the semaphore's scope.
    std::array<VkCommandBuffer, 1> compute_commands{ compute };
    std::array<vkexec::semaphore_submit, 1> compute_waits{ vkexec::semaphore_submit{ .semaphore_ = frame.graphics_done_,
      .stage_ = transfer ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT } };
    std::array<vkexec::semaphore_submit, 1> compute_signals{ vkexec::semaphore_submit{
      .semaphore_ = frame.compute_done_ } };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{ .command_buffers_ = compute_commands,
        .waits_ = compute_waits,
        .signals_ = compute_signals,
        .queue_ = compute_queue.queue_ }));

    std::array<VkCommandBuffer, 1> const composite_commands{ composite };
    std::array<vkexec::semaphore_submit, 1> const composite_waits{ vkexec::semaphore_submit{
      .semaphore_ = frame.compute_done_,
      .stage_ = transfer ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT } };
    std::array<vkexec::semaphore_submit, 1> const composite_signals{ vkexec::semaphore_submit{
      .semaphore_ = present_frame.render_finished_ } };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{ .command_buffers_ = composite_commands,
        .waits_ = composite_waits,
        .signals_ = composite_signals,
        .fence_ = execution->fence_,
        .queue_ = ctx.graphics_queue() }));
    execution->commands_ = commands.release();
    win.present(present_frame, present_frame.render_finished_);
    return execution;
  }

}// namespace

auto start_frame(vkexec::context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::examples::swapchain_image present_frame,
  vkexec::examples::glfw_window &win,
  queue_mode mode,
  vkexec::queue_ref compute_queue) -> std::unique_ptr<frame_execution>
{
  if (mode == queue_mode::single) {
    render_frame(ctx, frame, scene, vertices, indices, present_frame, win);
    return nullptr;
  }
  return submit_separated(ctx, frame, scene, vertices, indices, present_frame, win, compute_queue);
}


auto drain_frames(frame_executions &in_flight, vkexec::examples::smoke_frames *smoke) -> void
{
  for (auto &execution : in_flight) {
    if (execution) {
      execution->wait();
      if (smoke != nullptr) { smoke->complete(); }
      execution.reset();
    }
  }
}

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
  light_data const &light) -> void
{
  drain_frames(in_flight, smoke);
  win.wait_idle();
  for (frame_resources &frame : frames) { destroy_frame(win.ctx(), frame); }
  frames.clear();
  frames.reserve(frames_in_flight);
  for (std::size_t index = 0; index < frames_in_flight; ++index) {
    frames.push_back(make_frame(win, allocator, shader_dir, textures, material_sampler, bloom_sampler, compute, light));
  }
}

}// namespace vkexec::examples::async_compute
