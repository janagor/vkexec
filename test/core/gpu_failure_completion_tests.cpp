// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "gpu_failure_test_support.hpp"

TEST_CASE("submit_fence reports injected queue submission failure once", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  VkResult injected = VK_ERROR_DEVICE_LOST;
  SECTION("device lost") { injected = VK_ERROR_DEVICE_LOST; }
  SECTION("host memory exhausted") { injected = VK_ERROR_OUT_OF_HOST_MEMORY; }
  injected_submit_result.store(injected, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  dispatch.queue_submit2_ = failing_submit2;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(vkexec::detail::submit_fence(recorded_scope(*ctx)),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == injected);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("legacy and synchronization2 submission report injected Vulkan errors", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::synchronization_backend backend = vkexec::detail::synchronization_backend::legacy;
  SECTION("legacy") { backend = vkexec::detail::synchronization_backend::legacy; }
  SECTION("synchronization2")
  {
    if (!ctx->capabilities().synchronization2_) { SKIP("Synchronization2 is unavailable"); }
    backend = vkexec::detail::select_synchronization_backend(ctx->capabilities());
  }
  injected_submit_result.store(VK_ERROR_DEVICE_LOST, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = failing_submit;
  dispatch.queue_submit2_ = failing_submit2;
  dispatch_reset const installed{ dispatch, *ctx };

  auto scope = recorded_scope(*ctx);
  std::array<VkCommandBuffer, 1> const commands{ scope.cmd_ };
  vkexec::detail::queue_synchronization_state queue_state;
  auto const submitted = vkexec::detail::submit(vkexec::queue_submit{ .command_buffers_ = commands },
    ctx->compute_queue(),
    backend,
    ctx->capabilities().timeline_semaphore_,
    ctx->procs(),
    queue_state);
  REQUIRE_FALSE(submitted.has_value());
  REQUIRE(submitted.error().code_.value() == VK_ERROR_DEVICE_LOST);
}

TEST_CASE("submit_fence reports injected fence wait failure after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  VkResult injected = VK_ERROR_DEVICE_LOST;
  SECTION("device lost") { injected = VK_ERROR_DEVICE_LOST; }
  SECTION("host memory exhausted") { injected = VK_ERROR_OUT_OF_HOST_MEMORY; }
  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(injected, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_for_fences_ = fail_wait_once;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(vkexec::detail::submit_fence(recorded_scope(*ctx)),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == injected);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("submit_and_wait reports an injected wait failure after GPU retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  wait_failures.store(0, std::memory_order_relaxed);
  injected_wait_result.store(VK_ERROR_DEVICE_LOST, std::memory_order_relaxed);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.wait_for_fences_ = fail_wait_once;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(vkexec::detail::submit_and_wait(recorded_scope(*ctx)),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());

  vkexec::detail::set_test_vulkan_dispatch(nullptr);
  auto retry = vkexec::test::sync_wait_sender(vkexec::detail::submit_and_wait(recorded_scope(*ctx)));
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}

TEST_CASE("submit_fence reports injected fence status failure after retirement", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.get_fence_status_ = fail_fence_status;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(vkexec::detail::submit_fence(recorded_scope(*ctx)),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("completion waiter reports the exact queue idle failure", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_wait_idle_ = fail_queue_wait_idle;
  dispatch_reset const installed{ dispatch, *ctx };
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto enqueued = ::vkexec::detail::context_access::enqueue_fence_wait(*ctx,
    VK_NULL_HANDLE,
    VK_NULL_HANDLE,
    source.get_token(),
    [&counts](std::optional<vkexec::error> failure, bool /*stopped*/) noexcept -> void {
      if (failure) {
        counts.error_code_.store(failure->code_.value(), std::memory_order_relaxed);
        counts.signal(counts.errors_);
      } else {
        counts.signal(counts.values_);
      }
    });
  REQUIRE(enqueued.has_value());
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());
}

TEST_CASE("static pass graph reports a recording failure once and skips later steps", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  int first = 0;
  int failing = 0;
  int skipped = 0;
  vkexec::pass_graph_sender<failing_record_step, failing_record_step, failing_record_step> graph{
    .state_ = vkexec::detail::context_access::state(*ctx),
    .steps_ =
      std::tuple{
        failing_record_step{ .recorded_ = &first },
        failing_record_step{ .recorded_ = &failing, .fail_ = true },
        failing_record_step{ .recorded_ = &skipped },
      },
    .step_queues_ = {},
    .step_predecessors_ = {},
    .presentation_ = {},
    .current_queue_ = {},
  };
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation =
    stdexec::connect(std::move(graph), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.exactly_one());
  REQUIRE(first == one_completion);
  REQUIRE(failing == one_completion);
  REQUIRE(skipped == 0);
  auto retry = vkexec::test::sync_wait_sender(vkexec::detail::submit_and_wait(recorded_scope(*ctx)));
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}

TEST_CASE("dynamic pass graph reports a recording failure once and skips later steps", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  int first = 0;
  int failing = 0;
  int skipped = 0;
  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append(vkexec::make_pass_adaptor(failing_record_step{ .recorded_ = &first }));
  graph_builder.append(vkexec::make_pass_adaptor(failing_record_step{ .recorded_ = &failing, .fail_ = true }));
  graph_builder.append(vkexec::make_pass_adaptor(failing_record_step{ .recorded_ = &skipped }));
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto graph = std::move(graph_builder).build();
  auto operation =
    stdexec::connect(std::move(graph), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.exactly_one());
  REQUIRE(first == one_completion);
  REQUIRE(failing == one_completion);
  REQUIRE(skipped == 0);
  auto retry = vkexec::test::sync_wait_sender(vkexec::detail::submit_and_wait(recorded_scope(*ctx)));
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}

TEST_CASE("dynamic DAG retires an accepted branch when another submit fails", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  auto const compute = ctx->compute_queue_ref();
  auto const graphics = ctx->graphics_queue_ref();
  vkexec::queue_ref second_queue = compute;
  SECTION("single queue") { second_queue = compute; }
  SECTION("distinct queues")
  {
    if (graphics.queue_ == VK_NULL_HANDLE || vkexec::detail::same_queue(graphics, compute)) {
      SKIP("a distinct graphics queue is unavailable");
    }
    second_queue = graphics;
  }

  auto graph_builder = vkexec::dynamic_graph_builder{ ctx->get_scheduler() };
  graph_builder.append_queue(compute);
  (void)graph_builder.append_after({}, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));
  graph_builder.append_queue(second_queue);
  auto const failing_branch =
    graph_builder.append_after({}, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));
  std::array const dependency{ failing_branch };
  graph_builder.append_queue(compute);
  (void)graph_builder.append_after(
    dependency, vkexec::custom_pass(vkexec::uses(), [](VkCommandBuffer /*cmd*/) -> void {}));

  branch_submit_calls.store(0, std::memory_order_relaxed);
  branch_accepted_submits.store(0, std::memory_order_relaxed);
  branch_rejected_submits.store(0, std::memory_order_relaxed);
  branch_real_submit2 = submit2_proc(*ctx);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = fail_second_submit;
  dispatch.queue_submit2_ = branch_real_submit2 ? fail_second_submit2 : nullptr;
  dispatch_reset const installed{ dispatch, *ctx };
  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto graph = std::move(graph_builder).build();
  auto operation =
    stdexec::connect(std::move(graph), recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);

  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == VK_ERROR_DEVICE_LOST);
  REQUIRE(counts.exactly_one());
  REQUIRE(branch_submit_calls.load() == expected_branch_submits);
  REQUIRE(branch_accepted_submits.load() == one_completion);
  REQUIRE(branch_rejected_submits.load() == one_completion);
}

#if VKEXEC_HAS_EXCEPTIONS
TEST_CASE("submit_fence reclaims submitted work when waiter enqueue throws", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.fail_enqueue_ = fail_enqueue;
  dispatch_reset const installed{ dispatch, *ctx };

  stdexec::inplace_stop_source source;
  terminal_counts counts;
  auto operation = stdexec::connect(vkexec::detail::submit_fence(recorded_scope(*ctx)),
    recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
  stdexec::start(operation);
  REQUIRE(counts.wait());
  REQUIRE(counts.errors_.load() == one_completion);
  REQUIRE(counts.error_code_.load() == static_cast<int>(vkexec::errc::unexpected_exception));
  REQUIRE(counts.exactly_one());
}
#endif

TEST_CASE("concurrent submit_fence cancellation produces one completion per operation", "[vkexec][gpu][stress]")
{
  auto ctx = vkexec::test::require_context();
  auto const submit2 = submit2_proc(*ctx);
  normal_submit2.store(submit2, std::memory_order_release);
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.queue_submit_ = checkpoint_submit;
  dispatch.queue_submit2_ = submit2 != nullptr ? checkpoint_submit2 : nullptr;
  dispatch_reset const installed{ dispatch, *ctx };
  int const iterations = environment_number("VKEXEC_GPU_STRESS_ITERATIONS", default_stress_iterations);
  std::uint32_t const seed = environment_number("VKEXEC_GPU_STRESS_SEED", default_stress_seed);
  std::barrier start{ stress_threads };
  std::atomic<int> passed{ 0 };
  std::array<std::thread, stress_threads> submitters;

  for (int index = 0; index < stress_threads; ++index) {
    submitters.at(static_cast<std::size_t>(index)) = std::thread([&, index]() -> void {
      std::uint32_t random = seed + static_cast<std::uint32_t>(index);
      start.arrive_and_wait();
      for (int iteration = 0; iteration < iterations; ++iteration) {
        random = random * random_multiplier + random_increment;
        auto opened = vkexec::detail::submit_scope::open(*ctx);
        if (!opened) { return; }
        auto scope = vkexec::expected_take(opened);
        if (!scope.end_recording()) { return; }
        stdexec::inplace_stop_source source;
        terminal_counts counts;
        auto operation = stdexec::connect(vkexec::detail::submit_fence(std::move(scope)),
          recording_receiver{ .counts_ = &counts, .token_ = source.get_token() });
        std::uint32_t const mode = random % cancellation_modes;
        if (mode == 0U) { source.request_stop(); }
        if (mode == 1U) {
          submit_gate gate;
          gate.real_submit2_ = submit2;
          std::thread starter{ [&operation, &gate]() -> void {
            thread_gate = &gate;
            stdexec::start(operation);
            thread_gate = nullptr;
          } };
          bool const submitted = gate.submitted_.try_acquire_for(completion_timeout);
          source.request_stop();
          gate.release_.release();
          starter.join();
          if (!submitted) { std::terminate(); }
        } else {
          int submit_calls = 0;
          thread_submit_calls = &submit_calls;
          stdexec::start(operation);
          thread_submit_calls = nullptr;
          if (mode == 0U && submit_calls != 0) { return; }
        }
        if (!counts.wait()) { std::terminate(); }
        if (mode == 0U && counts.stopped_.load() != one_completion) { return; }
        if (mode == 1U && counts.stopped_.load() != one_completion) { return; }
        if (mode == 2U) {
          int const values_before_stop = counts.values_.load();
          source.request_stop();
          if (counts.values_.load() != values_before_stop || counts.completions_.load() != one_completion) { return; }
        }
        if (!counts.exactly_one() || counts.errors_.load() != 0) { return; }
        passed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto &submitter : submitters) { submitter.join(); }
  REQUIRE(passed.load() == stress_threads * iterations);
  auto retry = vkexec::test::sync_wait_sender(vkexec::detail::submit_and_wait(recorded_scope(*ctx)));
  REQUIRE(vkexec::test::sync_wait_completed(retry));
}


// NOLINTEND(readability-function-cognitive-complexity)

#if VKEXEC_HAS_EXCEPTIONS
namespace {
std::atomic<bool> fail_completion_poll_once{ false };
std::atomic<std::binary_semaphore *> completion_fault_observed{ nullptr };

auto injected_completion_allocation_failure() -> bool
{
  if (!fail_completion_poll_once.exchange(false)) { return false; }
  if (auto *observed = completion_fault_observed.load()) { observed->release(); }
  return true;
}

struct blocked_submission
{
  vkexec::context &ctx_;
  VkEvent event_{ VK_NULL_HANDLE };
  VkFence fence_{ VK_NULL_HANDLE };
  VkCommandBuffer cmd_{ VK_NULL_HANDLE };
  bool submitted_{};
  bool armed_{};
  bool completion_observed_{};
  std::shared_ptr<terminal_counts> counts_{};
  std::binary_semaphore observed_{ 0 };

  ~blocked_submission()
  {
    // Always unblock the queue, including when an assertion fails.
    if (event_ != VK_NULL_HANDLE) { (void)vkSetEvent(ctx_.device(), event_); }
    if (submitted_) { (void)vkWaitForFences(ctx_.device(), 1, &fence_, VK_TRUE, UINT64_MAX); }
    if (armed_ && !completion_observed_ && !counts_->wait()) { std::terminate(); }
    if (cmd_ != VK_NULL_HANDLE) { ctx_.free_command_buffer(cmd_); }
    if (fence_ != VK_NULL_HANDLE) { vkDestroyFence(ctx_.device(), fence_, nullptr); }
    if (event_ != VK_NULL_HANDLE) { vkDestroyEvent(ctx_.device(), event_, nullptr); }
    completion_fault_observed = nullptr;
  }
};
}// namespace

TEST_CASE("prepared wait survives a worker allocation fault after arm", "[vkexec][gpu][failure]")
{
  auto ctx = vkexec::test::require_context();
  blocked_submission work{ *ctx };
  VkEventCreateInfo event_info{};
  event_info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
  REQUIRE(vkCreateEvent(ctx->device(), &event_info, nullptr, &work.event_) == VK_SUCCESS);
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  REQUIRE(vkCreateFence(ctx->device(), &fence_info, nullptr, &work.fence_) == VK_SUCCESS);
  auto allocated = ctx->allocate_command_buffer();
  REQUIRE(allocated.has_value());
  work.cmd_ = *allocated;
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  REQUIRE(vkBeginCommandBuffer(work.cmd_, &begin) == VK_SUCCESS);
  vkCmdWaitEvents(work.cmd_,
    1,
    &work.event_,
    VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    0,
    nullptr,
    0,
    nullptr,
    0,
    nullptr);
  REQUIRE(vkEndCommandBuffer(work.cmd_) == VK_SUCCESS);

  auto counts = std::make_shared<terminal_counts>();
  work.counts_ = counts;
  auto registration = ::vkexec::detail::context_access::prepare_borrowed_fence_wait(
    *ctx, {}, [counts](std::optional<vkexec::error> failure, bool stopped) noexcept -> void {
      if (failure) {
        counts->error_code_ = failure->code_.value();
        counts->signal(counts->errors_);
      } else if (stopped) {
        counts->signal(counts->stopped_);
      } else {
        counts->signal(counts->values_);
      }
    });
  REQUIRE(registration.has_value());
  std::array<VkCommandBuffer, 1> const commands{ work.cmd_ };
  REQUIRE(ctx->submit(vkexec::queue_submit{ .command_buffers_ = commands, .fence_ = work.fence_ }));
  work.submitted_ = true;
  completion_fault_observed = &work.observed_;
  fail_completion_poll_once = true;
  vkexec::detail::test_vulkan_dispatch dispatch;
  dispatch.fail_completion_poll_ = injected_completion_allocation_failure;
  dispatch_reset const installed{ dispatch, *ctx };
  (*registration)->arm(work.fence_);
  work.armed_ = true;

  // The worker fault is now after successful submission and arm. The fallback
  // must keep waiting for the host-controlled GPU event instead of completing.
  bool const fault_seen = work.observed_.try_acquire_for(completion_timeout);
  CHECK(counts->completions_.load() == 0);
  REQUIRE(vkSetEvent(ctx->device(), work.event_) == VK_SUCCESS);
  bool const completed = counts->wait();
  work.completion_observed_ = completed;
  REQUIRE(fault_seen);
  REQUIRE(completed);
  REQUIRE(vkGetFenceStatus(ctx->device(), work.fence_) == VK_SUCCESS);
  REQUIRE(counts->errors_.load() == one_completion);
  REQUIRE(counts->error_code_.load() == static_cast<int>(vkexec::errc::unexpected_exception));
  REQUIRE(counts->exactly_one());
}
#endif
