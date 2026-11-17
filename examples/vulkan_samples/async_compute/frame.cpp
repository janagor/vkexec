#include "frame.hpp"
#include "../common/ktx_texture.hpp"
#include "../common/sampler.hpp"
#include "common/smoke_frames.hpp"
#include "glfw_presenter.hpp"
#include "load_gltf_mesh.hpp"
#include "scene.hpp"
#include "sync_wait_helpers.hpp"
#include <cstdint>
#include <filesystem>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_vma/allocator.hpp>


#include <vkexec/pass.hpp>
#include <vkexec/queue_submit.hpp>
#include <vkexec/result.hpp>
#include <vkexec_graphics/present.hpp>

#include <stdexec/execution.hpp>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace vkexec::examples::async_compute {
namespace {

  struct frame_receiver
  {
    using receiver_concept = stdexec::receiver_t;

    std::promise<vkexec::status> *completion_{ nullptr };

    auto set_value() const && noexcept -> void { completion_->set_value(vkexec::status{}); }
    auto set_error(vkexec::error err) const && noexcept -> void
    { completion_->set_value(vkexec::fail(std::move(err))); }
    auto set_error(std::exception_ptr const & /*exception*/) const && noexcept -> void
    {
      completion_->set_value(vkexec::fail(vkexec::errc::unexpected_exception, "frame graph failed with an exception"));
    }
    auto set_stopped() const && noexcept -> void
    { completion_->set_value(vkexec::fail(vkexec::errc::cancelled, "frame graph stopped")); }
    // cppcheck-suppress functionStatic
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] auto get_env() const noexcept -> stdexec::env<> { return {}; }
  };

  using recorder = std::function<vkexec::status(VkCommandBuffer)>;
  using frame_sender =
    decltype(stdexec::schedule(std::declval<vkexec::scheduler>()) | vkexec::on_queue(std::declval<vkexec::queue_ref>())
             | vkexec::custom_pass(std::declval<recorder>())
             | vkexec::present(std::declval<vkexec::owned::presenter &>(), std::declval<vkexec::acquired_frame>()));

  struct sequence_frame final : frame_execution
  {
    using operation = decltype(stdexec::connect(std::declval<frame_sender>(), frame_receiver{}));

    std::promise<vkexec::status> completion_;
    std::future<vkexec::status> completed_;
    operation op_;

    explicit sequence_frame(frame_sender sender)
      : completed_(completion_.get_future()), op_(stdexec::connect(std::move(sender), frame_receiver{ &completion_ }))
    { stdexec::start(op_); }

    sequence_frame(sequence_frame const &) = delete;
    auto operator=(sequence_frame const &) -> sequence_frame & = delete;
    sequence_frame(sequence_frame &&) = delete;
    auto operator=(sequence_frame &&) -> sequence_frame & = delete;
    ~sequence_frame() override
    {
      if (completed_.valid()) { completed_.wait(); }
    }

    auto wait() -> void override
    {
      if (completed_.valid()) { check(completed_.get()); }
    }
  };

  //! Owns submitted command buffers until a separated_frame takes them. On exceptional
  //! exit before that transfer, waits for the presentation fence and frees the buffers.
  struct submitted_command_guard
  {
    vkexec::context *ctx_{ nullptr };
    std::vector<VkCommandBuffer> commands_;
    VkDevice device_{ VK_NULL_HANDLE };
    VkFence fence_{ VK_NULL_HANDLE };

    submitted_command_guard(vkexec::context &ctx,
      std::vector<VkCommandBuffer> commands,
      VkDevice device,
      VkFence fence) noexcept
      : ctx_(&ctx), commands_(std::move(commands)), device_(device), fence_(fence)
    {}
    submitted_command_guard(submitted_command_guard const &) = delete;
    auto operator=(submitted_command_guard const &) -> submitted_command_guard & = delete;
    submitted_command_guard(submitted_command_guard &&other) noexcept
      : ctx_(std::exchange(other.ctx_, nullptr)), commands_(std::move(other.commands_)), device_(other.device_),
        fence_(other.fence_)
    {}
    auto operator=(submitted_command_guard &&) -> submitted_command_guard & = delete;
    ~submitted_command_guard()
    {
      if (ctx_ == nullptr) { return; }
      if (vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { (void)vkDeviceWaitIdle(device_); }
      for (VkCommandBuffer command : commands_) { ctx_->free_command_buffer(command); }
    }
  };

  struct separated_frame final : frame_execution
  {
    std::future<vkexec::status> completed_;
    vkexec::context *ctx_{ nullptr };
    std::vector<VkCommandBuffer> commands_;
    std::thread waiter_;

    separated_frame(std::promise<vkexec::status> promise, VkDevice device, VkFence fence, submitted_command_guard guard)
      : ctx_(guard.ctx_), commands_(std::move(guard.commands_))
    {
      guard.ctx_ = nullptr;
      completed_ = promise.get_future();
      try {
        waiter_ = std::thread([device, fence, promise = std::move(promise)]() mutable -> void {
          VkResult const result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
          if (result == VK_SUCCESS) {
            promise.set_value({});
          } else {
            promise.set_value(vkexec::fail(result, "async compute fence wait failed"));
          }
        });
      } catch (...) {
        (void)vkDeviceWaitIdle(device);
        for (VkCommandBuffer command : commands_) { ctx_->free_command_buffer(command); }
        commands_.clear();
        throw;
      }
    }

    separated_frame(separated_frame const &) = delete;
    auto operator=(separated_frame const &) -> separated_frame & = delete;
    separated_frame(separated_frame &&) = delete;
    auto operator=(separated_frame &&) -> separated_frame & = delete;
    ~separated_frame() override
    {
      if (waiter_.joinable()) { waiter_.join(); }
      if (completed_.valid()) { (void)completed_.get(); }
      for (VkCommandBuffer command : commands_) { ctx_->free_command_buffer(command); }
    }

    auto wait() -> void override
    {
      if (waiter_.joinable()) { waiter_.join(); }
      vkexec::status result{};
      if (completed_.valid()) { result = completed_.get(); }
      for (VkCommandBuffer command : commands_) { ctx_->free_command_buffer(command); }
      commands_.clear();
      check(result);
    }
  };

  auto render_frame(vkexec::context &ctx,
    frame_resources const &frame,
    vkexec::examples::gltf_mesh_data const &scene,
    VkBuffer vertices,
    VkBuffer indices,
    vkexec::acquired_frame present_frame,
    vkexec::examples::glfw_presenter &win) -> frame_sender
  {
    recorder record = [&ctx, &frame, &scene, vertices, indices, present_frame, &win](
                        VkCommandBuffer cmd) -> vkexec::status {
      return record_commands(ctx,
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
        VK_QUEUE_FAMILY_IGNORED);
    };
    return stdexec::schedule(ctx.get_scheduler()) | vkexec::on_queue(ctx.graphics_queue_ref())
           | vkexec::custom_pass(std::move(record)) | vkexec::present(win.target(), present_frame);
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
    vkexec::acquired_frame present_frame,
    vkexec::examples::glfw_presenter &win,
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

    std::array<VkCommandBuffer, 1> graphics_commands{ graphics };
    std::array<vkexec::semaphore_submit, 1> graphics_signals{ vkexec::semaphore_submit{
      .semaphore_ = frame.graphics_done_ } };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{
        .command_buffers_ = graphics_commands, .signals_ = graphics_signals, .queue_ = ctx.graphics_queue() }));

    std::array<VkCommandBuffer, 1> compute_commands{ compute };
    std::array<vkexec::semaphore_submit, 1> compute_waits{ vkexec::semaphore_submit{
      .semaphore_ = frame.graphics_done_, .stage_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT } };
    std::array<vkexec::semaphore_submit, 1> compute_signals{ vkexec::semaphore_submit{
      .semaphore_ = frame.compute_done_ } };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{ .command_buffers_ = compute_commands,
        .waits_ = compute_waits,
        .signals_ = compute_signals,
        .queue_ = compute_queue.queue_ }));

    auto sync_result = win.target().submission_sync(present_frame);
    if (!sync_result) {
      (void)vkDeviceWaitIdle(ctx.device());
      vkexec::examples::abort_with_error(sync_result.error());
    }
    auto sync = vkexec::expected_take(sync_result);
    if (vkResetFences(ctx.device(), 1, &sync.fence_) != VK_SUCCESS) {
      (void)vkDeviceWaitIdle(ctx.device());
      vkexec::examples::fail_check("vkResetFences failed");
    }
    std::array<VkCommandBuffer, 1> composite_commands{ composite };
    std::array<vkexec::semaphore_submit, 2> composite_waits{
      vkexec::semaphore_submit{ .semaphore_ = frame.compute_done_, .stage_ = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT },
      sync.image_available_wait_,
    };
    std::array<vkexec::semaphore_submit, 1> composite_signals{ sync.render_finished_signal_ };
    submit_or_idle(ctx,
      ctx.submit(vkexec::queue_submit{ .command_buffers_ = composite_commands,
        .waits_ = composite_waits,
        .signals_ = composite_signals,
        .fence_ = sync.fence_,
        .queue_ = ctx.graphics_queue() }));
    auto presented = win.target().present_submitted(present_frame);
    if (!presented) {
      (void)vkDeviceWaitIdle(ctx.device());
      vkexec::examples::abort_with_error(presented.error());
    }

    auto *const device = ctx.device();
    auto *const fence = sync.fence_;
    return std::make_unique<separated_frame>(
      std::promise<vkexec::status>{}, device, fence, submitted_command_guard{ ctx, commands.release(), device, fence });
  }

}// namespace

auto start_frame(vkexec::context &ctx,
  frame_resources const &frame,
  vkexec::examples::gltf_mesh_data const &scene,
  VkBuffer vertices,
  VkBuffer indices,
  vkexec::acquired_frame present_frame,
  vkexec::examples::glfw_presenter &win,
  queue_mode mode,
  vkexec::queue_ref compute_queue) -> std::unique_ptr<frame_execution>
{
  if (mode == queue_mode::single) {
    return std::make_unique<sequence_frame>(render_frame(ctx, frame, scene, vertices, indices, present_frame, win));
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

auto rebuild_frames(vkexec::examples::glfw_presenter &win,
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
