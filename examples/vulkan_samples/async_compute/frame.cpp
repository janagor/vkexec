#include "frame.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/smoke_frames.hpp"
#include "example_error.hpp"
#include "glfw_window.hpp"
#include "load_gltf_mesh.hpp"
#include "scene.hpp"
#include <cstdint>
#include <filesystem>
#include <vkexec/detail/error_helpers.hpp>
#include <vkexec/queue_context.hpp>


#include <vkexec/record.hpp>
#include <vkexec/submission_options.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace vkexec::examples::async_compute {
namespace {

  struct separated_frame final : frame_execution
  {
    vkexec::queue_context *ctx_;
    VkFence fence_{ VK_NULL_HANDLE };
    std::vector<VkCommandPool> pools_;

    explicit separated_frame(vkexec::queue_context &ctx) : ctx_(&ctx)
    {
      VkFenceCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (auto result = vkCreateFence(ctx_->device(), &info, nullptr, &fence_); result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::detail::make_vk_error(result, "create composite submission fence"));
      }
    }

    separated_frame(separated_frame const &) = delete;
    auto operator=(separated_frame const &) -> separated_frame & = delete;
    separated_frame(separated_frame &&) = delete;
    auto operator=(separated_frame &&) -> separated_frame & = delete;

    ~separated_frame() override
    {
      if (!pools_.empty()) { wait(); }
      vkDestroyFence(ctx_->device(), fence_, nullptr);
    }

    auto wait() -> void override
    {
      if (pools_.empty()) { return; }
      auto const result = vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX);
      if (result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::detail::make_vk_error(result, "wait for composite submission"));
      }
      for (VkCommandPool pool : pools_) { vkDestroyCommandPool(ctx_->device(), pool, nullptr); }
      pools_.clear();
    }
  };

  auto render_frame(vkexec::queue_context &ctx,
    frame_resources const &frame,
    vkexec::examples::gltf_mesh_data const &scene,
    VkBuffer vertices,
    VkBuffer indices,
    vkexec::examples::swapchain_image present_frame,
    vkexec::examples::glfw_window &win) -> void
  {
    std::array<vkexec::semaphore_op, 1> const signals{ vkexec::semaphore_op{
      .semaphore = present_frame.render_finished_, .value = 0, .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT } };
    auto work = stdexec::schedule(ctx.get_scheduler())
                | vkexec::record(
                  [&](VkCommandBuffer cmd) -> void {
                    record_commands(frame,
                      scene,
                      vertices,
                      indices,
                      present_frame,
                      win,
                      cmd,
                      frame_phase::all,
                      false,
                      VK_QUEUE_FAMILY_IGNORED,
                      VK_QUEUE_FAMILY_IGNORED);
                  },
                  { .signals = signals });
    if (!stdexec::sync_wait(work)) { ::vkexec::examples::fail_check("Vulkan execution stopped"); }
    win.present(present_frame, present_frame.render_finished_);
  }

  struct command_list
  {
    VkDevice device_;
    std::vector<VkCommandPool> pools_;

    explicit command_list(VkDevice device) : device_(device) { pools_.reserve(3); }
    command_list(command_list const &) = delete;
    auto operator=(command_list const &) -> command_list & = delete;
    command_list(command_list &&) = delete;
    auto operator=(command_list &&) -> command_list & = delete;
    ~command_list()
    {
      for (VkCommandPool pool : pools_) { vkDestroyCommandPool(device_, pool, nullptr); }
    }

    auto begin(std::uint32_t family) -> VkCommandBuffer
    {
      VkCommandPoolCreateInfo pool_info{};
      pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      pool_info.queueFamilyIndex = family;
      VkCommandPool pool = VK_NULL_HANDLE;
      if (auto result = vkCreateCommandPool(device_, &pool_info, nullptr, &pool); result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::detail::make_vk_error(result, "create frame command pool"));
      }
      pools_.push_back(pool);

      VkCommandBufferAllocateInfo allocation{};
      allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      allocation.commandPool = pool;
      allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      allocation.commandBufferCount = 1;
      VkCommandBuffer command = VK_NULL_HANDLE;
      if (auto result = vkAllocateCommandBuffers(device_, &allocation, &command); result != VK_SUCCESS) {
        vkexec::examples::abort_with_error(vkexec::detail::make_vk_error(result, "allocate frame command buffer"));
      }
      VkCommandBufferBeginInfo info{};
      info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(command, &info) != VK_SUCCESS) {
        vkexec::examples::fail_check("vkBeginCommandBuffer failed");
      }
      return command;
    }

    static auto end(VkCommandBuffer command) -> void
    {
      if (vkEndCommandBuffer(command) != VK_SUCCESS) { vkexec::examples::fail_check("vkEndCommandBuffer failed"); }
    }

    auto release() -> std::vector<VkCommandPool> { return std::exchange(pools_, {}); }
  };

  auto submit(vkexec::queue_context &ctx,
    VkCommandBuffer cmd,
    std::span<VkSemaphoreSubmitInfo const> waits,
    VkSemaphoreSubmitInfo const &signal,
    VkFence fence = VK_NULL_HANDLE) -> void
  {
    VkCommandBufferSubmitInfo const command{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .pNext = nullptr, .commandBuffer = cmd, .deviceMask = 1
    };
    VkSubmitInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    info.waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits.size());
    info.pWaitSemaphoreInfos = waits.data();
    info.commandBufferInfoCount = 1;
    info.pCommandBufferInfos = &command;
    info.signalSemaphoreInfoCount = 1;
    info.pSignalSemaphoreInfos = &signal;
    auto const result = [&]() -> VkResult {
      auto const guard = ctx.lock_queue();
      return vkQueueSubmit2(ctx.queue(), 1, &info, fence);
    }();
    if (result != VK_SUCCESS) { abort_with_error(vkexec::detail::make_vk_error(result, "submit frame")); }
  }

  auto semaphore_info(VkSemaphore semaphore, VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
    -> VkSemaphoreSubmitInfo
  {
    return { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .pNext = nullptr,
      .semaphore = semaphore,
      .value = 0,
      .stageMask = stage,
      .deviceIndex = 0 };
  }

  auto submit_separated(vkexec::queue_context &ctx,
    frame_resources const &frame,
    vkexec::examples::gltf_mesh_data const &scene,
    VkBuffer vertices,
    VkBuffer indices,
    vkexec::examples::swapchain_image present_frame,
    vkexec::examples::glfw_window &win,
    vkexec::queue_context &compute_ctx) -> std::unique_ptr<frame_execution>
  {
    bool const transfer = compute_ctx.queue_family() != ctx.queue_family();
    auto const graphics_family = ctx.queue_family();
    auto const compute_family = compute_ctx.queue_family();
    command_list commands{ ctx.device() };
    VkCommandBuffer graphics = commands.begin(graphics_family);
    record_commands(frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      graphics,
      frame_phase::graphics,
      transfer,
      graphics_family,
      compute_family);
    commands.end(graphics);
    VkCommandBuffer compute = commands.begin(compute_family);
    record_commands(frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      compute,
      frame_phase::compute,
      transfer,
      graphics_family,
      compute_family);
    commands.end(compute);
    VkCommandBuffer composite = commands.begin(graphics_family);
    record_commands(frame,
      scene,
      vertices,
      indices,
      present_frame,
      win,
      composite,
      frame_phase::composite,
      transfer,
      graphics_family,
      compute_family);
    commands.end(composite);

    auto execution = std::make_unique<separated_frame>(ctx);
    submit(ctx, graphics, {}, semaphore_info(frame.graphics_done_));

    // Ownership transfers use barriers without maintenance8's all-stages flag.
    // Wait for ALL_COMMANDS so the acquire operation is in the semaphore's scope.
    std::array const compute_waits{ semaphore_info(
      frame.graphics_done_, transfer ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) };
    submit(compute_ctx, compute, compute_waits, semaphore_info(frame.compute_done_));

    std::array const composite_waits{ semaphore_info(
      frame.compute_done_, transfer ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) };
    submit(ctx, composite, composite_waits, semaphore_info(present_frame.render_finished_), execution->fence_);
    execution->pools_ = commands.release();
    win.present(present_frame, present_frame.render_finished_);
    return execution;
  }

}// namespace

auto start_frame(vkexec::queue_context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::examples::swapchain_image present_frame,
  vkexec::examples::glfw_window &win,
  queue_mode mode,
  vkexec::queue_context &compute_ctx) -> std::unique_ptr<frame_execution>
{
  if (mode == queue_mode::single) {
    render_frame(ctx, frame, scene, vertices, indices, present_frame, win);
    return nullptr;
  }
  return submit_separated(ctx, frame, scene, vertices, indices, present_frame, win, compute_ctx);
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
    frames.push_back(make_frame(win, shader_dir, textures, material_sampler, bloom_sampler, compute, light));
  }
}

}// namespace vkexec::examples::async_compute
