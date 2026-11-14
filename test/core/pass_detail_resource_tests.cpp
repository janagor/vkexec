// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexec/execution.hpp>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "pass_detail_test_support.hpp"
#include "vkexec/barrier_params.hpp"
#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/pass_lowering.hpp"
#include "vkexec/detail/pass_steps.hpp"
#include "vkexec/detail/pass_types.hpp"
#include "vkexec/detail/resource_state_tracker.hpp"
#include "vkexec/detail/resource_state_tracker_helpers.hpp"
#include "vkexec/detail/sender_expr.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/pipeline.hpp"
#include "vkexec/queue_submit.hpp"
#include "vkexec/resource_table.hpp"
#include "vkexec/resource_use.hpp"
#include "vkexec/result.hpp"
#include "vkexec/scheduler.hpp"
#include "vkexec/submit_scope.hpp"

namespace vkexec {
class context;
}// namespace vkexec

namespace {

auto add_resource_dependencies_reference(vkexec::detail::execution_plan &plan,
  vkexec::detail::resource_sync_plan const &sync) -> void
{
  for (auto const &[source, destination] : sync.dependencies_) {
    std::size_t source_batch{};
    std::size_t destination_batch{};
    for (std::size_t index{}; index < plan.batches_.size(); ++index) {
      auto const &batch = plan.batches_.at(index);
      if (source >= batch.first_step_ && source < batch.end_step_) { source_batch = index; }
      if (destination >= batch.first_step_ && destination < batch.end_step_) { destination_batch = index; }
    }
    if (source_batch == destination_batch) { continue; }
    auto &incoming = plan.batches_.at(destination_batch).predecessors_;
    if (std::ranges::find(incoming, source_batch) == incoming.end()) { incoming.push_back(source_batch); }
  }
}

auto require_same_batches(vkexec::detail::execution_plan const &actual, vkexec::detail::execution_plan const &expected)
  -> void
{
  REQUIRE(actual.batches_.size() == expected.batches_.size());
  for (std::size_t index{}; index < actual.batches_.size(); ++index) {
    auto const &lhs = actual.batches_.at(index);
    auto const &rhs = expected.batches_.at(index);
    REQUIRE(lhs.queue_.queue_ == rhs.queue_.queue_);
    REQUIRE(lhs.queue_.family_ == rhs.queue_.family_);
    REQUIRE(lhs.first_step_ == rhs.first_step_);
    REQUIRE(lhs.end_step_ == rhs.end_step_);
    REQUIRE(lhs.predecessors_ == rhs.predecessors_);
  }
}

auto require_reference_match(vkexec::detail::execution_plan const &initial,
  vkexec::detail::resource_sync_plan const &sync) -> void
{
  auto expected = initial;
  auto actual = initial;
  auto const original_dependencies = sync.dependencies_;
  auto const original_step_count = sync.steps_.size();
  add_resource_dependencies_reference(expected, sync);
  vkexec::detail::add_resource_dependencies(actual, sync);
  require_same_batches(actual, expected);
  REQUIRE(sync.dependencies_ == original_dependencies);
  REQUIRE(sync.steps_.size() == original_step_count);
}

}// namespace

TEST_CASE("resource dependency mapping handles empty and unchanged plans", "[vkexec][pass]")
{
  vkexec::detail::execution_plan empty{};
  vkexec::detail::resource_sync_plan sync{};
  require_reference_match(empty, sync);

  sync.steps_.resize(single_step_count);
  empty.batches_.push_back(
    { .queue_ = {}, .first_step_ = first_step, .end_step_ = single_step_count, .predecessors_ = {} });
  require_reference_match(empty, sync);

  sync.steps_.resize(dag_step_count);
  empty.batches_.push_back(
    { .queue_ = {}, .first_step_ = single_step_count, .end_step_ = pair_step_count, .predecessors_ = {} });
  empty.batches_.push_back(
    { .queue_ = {}, .first_step_ = pair_step_count, .end_step_ = dag_step_count, .predecessors_ = {} });
  require_reference_match(empty, sync);
}

TEST_CASE("resource dependency mapping preserves multi-step batch order and duplicates", "[vkexec][pass]")
{
  constexpr std::size_t first_end = 3;
  constexpr std::size_t second_end = 5;
  constexpr std::size_t step_count = 8;
  constexpr std::size_t last_step = 7;
  constexpr std::size_t middle_step = 4;
  constexpr std::size_t later_step = 6;
  vkexec::detail::execution_plan plan{};
  plan.batches_ = {
    { .queue_ = { .family_ = default_family }, .first_step_ = first_step, .end_step_ = first_end, .predecessors_ = {} },
    { .queue_ = { .family_ = other_family }, .first_step_ = first_end, .end_step_ = second_end, .predecessors_ = {} },
    { .queue_ = { .family_ = default_family }, .first_step_ = second_end, .end_step_ = step_count, .predecessors_ = {} }
  };
  vkexec::detail::resource_sync_plan sync{};
  sync.steps_.resize(step_count);
  sync.dependencies_ = { { second_step, third_step },
    { second_step, middle_step },
    { first_end, later_step },
    { first_step, last_step },
    { second_step, middle_step } };
  require_reference_match(plan, sync);
  vkexec::detail::add_resource_dependencies(plan, sync);
  REQUIRE(plan.batches_.at(first_step).predecessors_.empty());
  REQUIRE(plan.batches_.at(second_step).predecessors_ == std::vector<std::size_t>{ first_step });
  REQUIRE(plan.batches_.at(third_step).predecessors_ == std::vector<std::size_t>{ second_step, first_step });
  require_reference_match(plan, sync);

  plan.batches_.at(second_step).predecessors_ = { first_step };
  plan.batches_.at(third_step).predecessors_ = { first_step };
  require_reference_match(plan, sync);
  vkexec::detail::add_resource_dependencies(plan, sync);
  REQUIRE(plan.batches_.at(third_step).predecessors_ == std::vector<std::size_t>{ first_step, second_step });
}

TEST_CASE("resource dependency mapping preserves fan-in", "[vkexec][pass]")
{
  vkexec::detail::execution_plan plan{};
  vkexec::detail::resource_sync_plan sync{};
  sync.steps_.resize(dag_step_count);
  for (std::size_t step{}; step < dag_step_count; ++step) {
    plan.batches_.push_back({ .queue_ = { .family_ = step % pair_step_count == 0 ? default_family : other_family },
      .first_step_ = step,
      .end_step_ = step + single_step_count,
      .predecessors_ = {} });
  }
  sync.dependencies_ = { { first_step, fourth_step }, { second_step, fourth_step }, { third_step, fourth_step } };
  require_reference_match(plan, sync);
  vkexec::detail::add_resource_dependencies(plan, sync);
  REQUIRE(
    plan.batches_.at(fourth_step).predecessors_ == std::vector<std::size_t>{ first_step, second_step, third_step });
}

TEST_CASE("resource dependency mapping matches scan reference on valid partitions", "[vkexec][pass]")
{
  constexpr std::uint32_t seed = 0xC0FFEE;
  constexpr std::uint32_t multiplier = 1664525;
  constexpr std::uint32_t increment = 1013904223;
  constexpr std::size_t trials_per_layout = 32;
  constexpr std::array<std::size_t, 6> step_counts{ 1, 2, 8, 32, 128, 512 };
  std::uint32_t state = seed;
  auto next = [&]() -> std::uint32_t {
    state = (state * multiplier) + increment;
    return state;
  };
  for (auto const step_count : step_counts) {
    for (std::size_t trial{}; trial < trials_per_layout; ++trial) {
      vkexec::detail::execution_plan plan{};
      vkexec::detail::resource_sync_plan sync{};
      sync.steps_.resize(step_count);
      std::size_t first{};
      while (first < step_count) {
        auto const remaining = step_count - first;
        auto const length = trial == 0 ? single_step_count : single_step_count + (next() % remaining);
        auto const index = plan.batches_.size();
        std::vector<std::size_t> predecessors;
        for (std::size_t previous{}; previous < index; ++previous) {
          if (next() % dag_step_count == 0) { predecessors.push_back(previous); }
        }
        plan.batches_.push_back(
          { .queue_ = { .family_ = next() % pair_step_count == 0 ? default_family : other_family },
            .first_step_ = first,
            .end_step_ = first + length,
            .predecessors_ = std::move(predecessors) });
        first += length;
      }
      REQUIRE(vkexec::detail::validate_execution_batches(plan, step_count));
      if (trial == 0) {
        for (std::size_t step = single_step_count; step < step_count; ++step) {
          sync.dependencies_.emplace_back(step - single_step_count, step);
        }
      }
      auto const edge_count = trial * step_count / dag_step_count;
      for (std::size_t edge{}; edge < edge_count; ++edge) {
        auto const source = static_cast<std::size_t>(next()) % step_count;
        auto const destination = source + (static_cast<std::size_t>(next()) % (step_count - source));
        if (source == destination) { continue; }
        sync.dependencies_.emplace_back(source, destination);
        if (edge % dag_step_count == 0) { sync.dependencies_.emplace_back(source, destination); }
      }
      require_reference_match(plan, sync);
    }
  }
}

TEST_CASE("ownership transfer collapses a reader frontier to one release", "[vkexec][pass]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, default_family));
  REQUIRE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), second_step, default_family));
  REQUIRE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_fragment), third_step, default_family));
  REQUIRE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), fourth_step, other_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ second_step, third_step }) != plan.dependencies_.end());
  REQUIRE(plan.steps_.at(second_step).buffers_after_.empty());
  REQUIRE(plan.steps_.at(third_step).buffers_after_.size() == 1);
  REQUIRE(plan.steps_.at(fourth_step).buffers_before_.size() == 1);
}

TEST_CASE("compute binding preserves a sampled descriptor's GENERAL layout", "[vkexec][pass]")
{
  char image_storage{};
  auto *const image = fake_image(&image_storage);
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_count_ = one_binding_count;
  pipe.binding_accesses_.push_back(vkexec::buffer_access::readonly);
  pipe.binding_kinds_.push_back(vkexec::resource_kind::sampled_image);
  auto const table = vkexec::bindings(vkexec::resource_binding{ .slot_ = sampled_binding,
    .resource_ = vkexec::sampled_image_resource(
      image, VK_NULL_HANDLE, color_range, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) });
  auto const bind = vkexec::bind_compute(pipe, VK_NULL_HANDLE, table);
  REQUIRE(bind.metadata_ == vkexec::resource_metadata_state::complete);
  REQUIRE(bind.images_.size() == single_step_count);

  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE(tracker.use(bind.images_.front(), first_step, default_family));
  auto const plan = std::move(tracker).finish();
  auto const &barrier = plan.steps_.front().images_before_.front();
  REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  REQUIRE(barrier.new_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(barrier.dst_access_ == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

TEST_CASE("compute binding rejects missing storage buffer metadata", "[vkexec][pass]")
{
  constexpr std::uint32_t storage_binding = 0;
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readonly };
  auto const table = vkexec::bindings(vkexec::resource_binding{
    .slot_ = storage_binding, .resource_ = vkexec::buffer_resource(VK_NULL_HANDLE, sizeof(std::uint32_t)) });
  auto const bind = vkexec::bind_compute(pipe, VK_NULL_HANDLE, table);
  REQUIRE(bind.metadata_ == vkexec::resource_metadata_state::partial);
}

TEST_CASE("opaque compute binding requires complete declarations before planning", "[vkexec][pass]")
{
  char storage{};
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readwrite };
  auto const opaque = vkexec::bind_compute(pipe);
  auto const queue = vkexec::queue_ref{ .family_ = default_family };
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  auto const missing =
    vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>{ .bind_ = opaque };
  REQUIRE_FALSE(vkexec::detail::declare_step_resources(missing, tracker, first_step, queue, false));

  auto const declared = vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>{
    .bind_ =
      opaque.with_resources({}, { vkexec::read_write(fake_buffer(&storage), vkexec::buffer_usage::storage_compute) })
  };
  REQUIRE(vkexec::detail::declare_step_resources(declared, tracker, first_step, queue, false));
}

TEST_CASE("descriptor-free compute binding remains complete", "[vkexec][pass]")
{
  vkexec::handles::compute_pipeline const pipe{};
  auto const bind = vkexec::bind_compute(pipe);
  REQUIRE(bind.metadata_ == vkexec::resource_metadata_state::complete);
  auto const step =
    vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>{ .bind_ = bind };
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE(vkexec::detail::declare_step_resources(
    step, tracker, first_step, vkexec::queue_ref{ .family_ = default_family }, false));
}

TEST_CASE("binding count prevents incomplete compute metadata from appearing empty", "[vkexec][pass]")
{
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_count_ = one_binding_count;
  auto const raw = vkexec::bind_compute(pipe);
  REQUIRE(raw.metadata_ == vkexec::resource_metadata_state::none);
  auto const inferred = vkexec::bind_compute(pipe, VK_NULL_HANDLE, vkexec::resource_table{});
  REQUIRE(inferred.metadata_ == vkexec::resource_metadata_state::partial);
}

TEST_CASE("no-push classic overload accepts explicit opaque resources", "[vkexec][pass]")
{
  char storage{};
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_count_ = one_binding_count;
  auto expression =
    vkexec::detail::pass_fragment_root{}
    | vkexec::compute_pass(pipe,
      VK_NULL_HANDLE,
      std::vector<vkexec::image_use>{},
      std::vector<vkexec::buffer_use>{ vkexec::write(fake_buffer(&storage), vkexec::buffer_usage::storage_compute) },
      one_binding_count);
  auto chain = vkexec::detail::collect_pass_chain(std::move(expression), vkexec::scheduler_env{});
  vkexec::queue_ref const queue{ .family_ = default_family };
  auto execution = vkexec::detail::plan_dag(chain.step_queues_, chain.step_predecessors_, queue);
  REQUIRE(execution);
  REQUIRE(vkexec::detail::plan_resource_sync(*execution, chain.steps_));
}

TEST_CASE("indirect dispatch tracks its buffer with explicit opaque declarations", "[vkexec][pass]")
{
  char storage{};
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readonly };
  auto const opaque = vkexec::bind_compute(pipe);
  auto const queue = vkexec::queue_ref{ .family_ = default_family };
  vkexec::detail::resource_state_tracker tracker{ pair_step_count };
  REQUIRE(tracker.use(
    vkexec::write(
      fake_buffer(&storage), VkDeviceSize{}, sizeof(VkDispatchIndirectCommand), vkexec::buffer_usage::storage_compute),
    first_step,
    default_family));
  auto const step = vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::indirect_dispatch>{
    .bind_ = opaque.with_resources({}, {}), .dispatch_info_ = { .buffer_ = fake_buffer(&storage) }
  };
  REQUIRE(vkexec::detail::declare_step_resources(step, tracker, second_step, queue, false));
  auto const plan = std::move(tracker).finish();
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ first_step, second_step }) != plan.dependencies_.end());
}

TEST_CASE("missing opaque metadata does not mutate indirect resource tracking", "[vkexec][pass]")
{
  char storage{};
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readonly };
  auto const step = vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::indirect_dispatch>{
    .bind_ = vkexec::bind_compute(pipe), .dispatch_info_ = { .buffer_ = fake_buffer(&storage) }
  };
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE_FALSE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = default_family }));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.empty());
  REQUIRE(plan.steps_.front().buffers_before_.empty());
}

TEST_CASE("partial compute metadata fails static and dynamic planning", "[vkexec][pass]")
{
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readonly };
  auto const partial = vkexec::bind_compute(pipe, VK_NULL_HANDLE, vkexec::resource_table{});
  REQUIRE(partial.metadata_ == vkexec::resource_metadata_state::partial);
  auto const step =
    vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>{ .bind_ = partial };
  vkexec::detail::execution_plan execution{};
  execution.batches_.push_back(
    vkexec::detail::execution_batch{ .queue_ = vkexec::queue_ref{ .family_ = default_family },
      .first_step_ = first_step,
      .end_step_ = single_step_count,
      .predecessors_ = {} });
  auto static_steps = std::tuple{ step };
  REQUIRE_FALSE(vkexec::detail::plan_resource_sync(execution, static_steps));
  std::vector<vkexec::detail::dynamic_pass_step> dynamic_steps;
  dynamic_steps.emplace_back(step);
  REQUIRE_FALSE(vkexec::detail::plan_resource_sync(execution, dynamic_steps));
}

TEST_CASE("parallel opaque branches require declarations and order conflicts", "[vkexec][pass]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readwrite };
  auto const opaque = vkexec::bind_compute(pipe);
  auto const writer = opaque.with_resources(
    {}, { vkexec::write(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) });
  auto const reader = opaque.with_resources(
    {}, { vkexec::read(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) });
  auto make_root = []() -> decltype(auto) {
    return vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; }));
  };
  auto expression = vkexec::detail::pass_fragment_root{} | make_root()
                    | vkexec::parallel(vkexec::compute_pass(writer, vkexec::dispatch{}),
                      vkexec::compute_pass(reader, vkexec::dispatch{}));
  auto chain = vkexec::detail::collect_pass_chain(std::move(expression), vkexec::scheduler_env{});
  vkexec::queue_ref const queue{ .family_ = default_family };
  auto execution = vkexec::detail::plan_dag(chain.step_queues_, chain.step_predecessors_, queue);
  REQUIRE(execution);
  auto synchronization = vkexec::detail::plan_resource_sync(*execution, chain.steps_);
  REQUIRE(synchronization);
  REQUIRE(std::ranges::find(synchronization->dependencies_, std::pair{ second_step, third_step })
          != synchronization->dependencies_.end());

  auto missing_expression = vkexec::detail::pass_fragment_root{} | make_root()
                            | vkexec::parallel(vkexec::compute_pass(opaque, vkexec::dispatch{}),
                              vkexec::compute_pass(reader, vkexec::dispatch{}));
  auto missing_chain = vkexec::detail::collect_pass_chain(std::move(missing_expression), vkexec::scheduler_env{});
  auto missing_execution =
    vkexec::detail::plan_dag(missing_chain.step_queues_, missing_chain.step_predecessors_, queue);
  REQUIRE(missing_execution);
  REQUIRE_FALSE(vkexec::detail::plan_resource_sync(*missing_execution, missing_chain.steps_));
}

TEST_CASE("explicit opaque accesses generate cross-queue dependencies and ownership", "[vkexec][pass]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readwrite };
  auto const opaque = vkexec::bind_compute(pipe);
  using step_type = vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>;
  auto const write_step =
    step_type{ .bind_ = opaque.with_resources(
                 {}, { vkexec::write(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) }) };
  auto const read_step =
    step_type{ .bind_ = opaque.with_resources(
                 {}, { vkexec::read(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) }) };
  auto const rewrite_step =
    step_type{ .bind_ = opaque.with_resources(
                 {}, { vkexec::write(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) }) };
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(vkexec::detail::declare_step_resources(
    write_step, tracker, first_step, vkexec::queue_ref{ .family_ = default_family }, true));
  REQUIRE(vkexec::detail::declare_step_resources(
    read_step, tracker, second_step, vkexec::queue_ref{ .family_ = other_family }, true));
  REQUIRE(vkexec::detail::declare_step_resources(
    rewrite_step, tracker, third_step, vkexec::queue_ref{ .family_ = other_family }, true));
  REQUIRE(vkexec::detail::declare_step_resources(
    rewrite_step, tracker, fourth_step, vkexec::queue_ref{ .family_ = other_family }, true));
  auto const plan = std::move(tracker).finish();
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ first_step, second_step }) != plan.dependencies_.end());
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ second_step, third_step }) != plan.dependencies_.end());
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ third_step, fourth_step }) != plan.dependencies_.end());
  REQUIRE_FALSE(plan.steps_.at(first_step).buffers_after_.empty());
  REQUIRE_FALSE(plan.steps_.at(second_step).buffers_before_.empty());
}

TEST_CASE("explicit opaque accesses order different queues in one family", "[vkexec][pass]")
{
  char storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  auto *const buffer = fake_buffer(&storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::handles::compute_pipeline pipe{};
  pipe.binding_accesses_ = { vkexec::buffer_access::readwrite };
  auto const opaque = vkexec::bind_compute(pipe);
  using step_type = vkexec::detail::compute_pass_step<vkexec::detail::no_push_constants, vkexec::dispatch>;
  auto const writer =
    step_type{ .bind_ = opaque.with_resources(
                 {}, { vkexec::write(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) }) };
  auto const reader =
    step_type{ .bind_ = opaque.with_resources(
                 {}, { vkexec::read(buffer, VkDeviceSize{}, byte_size, vkexec::buffer_usage::storage_compute) }) };
  vkexec::detail::resource_state_tracker tracker{ pair_step_count };
  REQUIRE(vkexec::detail::declare_step_resources(
    writer, tracker, first_step, vkexec::queue_ref{ .queue_ = first_queue, .family_ = default_family }, false));
  REQUIRE(vkexec::detail::declare_step_resources(
    reader, tracker, second_step, vkexec::queue_ref{ .queue_ = second_queue, .family_ = default_family }, false));
  auto const plan = std::move(tracker).finish();
  REQUIRE(std::ranges::find(plan.dependencies_, std::pair{ first_step, second_step }) != plan.dependencies_.end());
}

TEST_CASE("resource tracking plans cross family release and acquire", "[vkexec][pass]")
{
  char storage{};
  constexpr std::uint32_t graphics_family = 2;
  constexpr std::uint32_t compute_family = 3;
  vkexec::detail::resource_state_tracker tracker{ pair_step_count };
  REQUIRE(tracker.use(vkexec::write(fake_image(&storage), color_range, vkexec::image_usage::color_attachment),
    first_step,
    graphics_family));
  REQUIRE(tracker.use(vkexec::read(fake_image(&storage), color_range, vkexec::image_usage::sampled_compute),
    second_step,
    compute_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_after_.size() == 1);
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == 1);
  auto const &release = plan.steps_.at(first_step).images_after_.front();
  auto const &acquire = plan.steps_.at(second_step).images_before_.front();
  REQUIRE(release.src_queue_family_ == graphics_family);
  REQUIRE(release.dst_queue_family_ == compute_family);
  REQUIRE(release.dst_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(acquire.src_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(acquire.dst_stage_ == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  REQUIRE(release.new_layout_ == acquire.new_layout_);
}

TEST_CASE("resource tracking requires an initial layout for first reads", "[vkexec][pass]")
{
  char storage{};
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE_FALSE(tracker.use(
    vkexec::read(fake_image(&storage), color_range, vkexec::image_usage::sampled_compute), first_step, default_family));
  REQUIRE(tracker.use(vkexec::read(fake_image(&storage),
                        color_range,
                        vkexec::image_usage::sampled_compute,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
    first_step,
    default_family));
}

TEST_CASE("resource tracking uses semaphore ordering across queues in one family", "[vkexec][pass]")
{
  char image_storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::detail::resource_state_tracker tracker{ pair_step_count };
  REQUIRE(tracker.use(vkexec::write(fake_image(&image_storage), color_range, vkexec::image_usage::color_attachment),
    first_step,
    default_family,
    first_queue));
  REQUIRE(tracker.use(vkexec::read(fake_image(&image_storage), color_range, vkexec::image_usage::sampled_compute),
    second_step,
    default_family,
    second_queue));

  auto const plan = std::move(tracker).finish();
  auto const &barrier = plan.steps_.at(second_step).images_before_.front();
  REQUIRE(barrier.src_stage_ == VK_PIPELINE_STAGE_2_NONE);
  REQUIRE(barrier.src_access_ == VK_ACCESS_2_NONE);
  REQUIRE(barrier.dst_stage_ == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
}

TEST_CASE("resource tracking rejects access incompatible with image usage", "[vkexec][pass]")
{
  char storage{};
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  auto *const image = fake_image(&storage);
  REQUIRE_FALSE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::sampled_fragment), first_step, default_family));
  REQUIRE_FALSE(tracker.use(
    vkexec::read(image, color_range, vkexec::image_usage::transfer_destination), first_step, default_family));
}

TEST_CASE("resource tracking rejects access incompatible with buffer usage", "[vkexec][pass]")
{
  char storage{};
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  auto *const buffer = fake_buffer(&storage);
  REQUIRE_FALSE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::vertex), first_step, default_family));
  REQUIRE_FALSE(
    tracker.use(vkexec::read(buffer, vkexec::buffer_usage::transfer_destination), first_step, default_family));
}

TEST_CASE("uniform buffer usage selects one shader stage", "[vkexec][pass]")
{
  char compute_storage{};
  char vertex_storage{};
  auto const compute = vkexec::read(fake_buffer(&compute_storage), vkexec::buffer_usage::uniform_compute);
  auto const vertex = vkexec::read(fake_buffer(&vertex_storage), vkexec::buffer_usage::uniform_vertex);
  REQUIRE(vkexec::detail::buffer_scope(compute).stage_ == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  REQUIRE(vkexec::detail::buffer_scope(vertex).stage_ == VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
}

TEST_CASE("resource tracking rejects two declarations in one pass", "[vkexec][pass]")
{
  char image_storage{};
  char buffer_storage{};
  auto *const image = fake_image(&image_storage);
  auto *const buffer = fake_buffer(&buffer_storage);
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::color_attachment), first_step, default_family));
  REQUIRE_FALSE(
    tracker.use(vkexec::read(image, color_range, vkexec::image_usage::sampled_fragment), first_step, default_family));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, default_family));
  REQUIRE_FALSE(tracker.use(vkexec::read(buffer, vkexec::buffer_usage::storage_compute), first_step, default_family));
}

TEST_CASE("presentation validation checks the declared image subresources", "[vkexec][pass]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::execution_plan execution{};
  execution.batches_.push_back(vkexec::detail::execution_batch{
    .queue_ = {}, .first_step_ = first_step, .end_step_ = single_step_count, .predecessors_ = {} });
  auto declaration = vkexec::write(image, color_range, vkexec::image_usage::color_attachment);
  declaration.final_layout_ = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  vkexec::detail::resource_state_tracker tracker{ single_step_count };
  REQUIRE(tracker.use(declaration, first_step, default_family));
  auto plan = std::move(tracker).finish();
  REQUIRE(vkexec::detail::validate_presentation_image(plan, execution, image));
  plan.image_uses_.front().range_.baseMipLevel = 1;
  REQUIRE_FALSE(vkexec::detail::validate_presentation_image(plan, execution, image));
  plan.image_uses_.front().range_ = color_range;
  plan.image_uses_.front().range_.baseArrayLayer = 1;
  REQUIRE_FALSE(vkexec::detail::validate_presentation_image(plan, execution, image));
}

TEST_CASE("resource planning keeps disjoint dynamic graph branches independent", "[vkexec][pass][ranges]")
{
  char storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::dynamic_graph_builder builder{ vkexec::scheduler{ nullptr } };
  auto const record = [](VkCommandBuffer) -> void {};
  auto const first = builder.add_after({},
    vkexec::custom_pass(
      vkexec::uses(vkexec::write(buffer, 0, byte_size, vkexec::buffer_usage::storage_compute)), record));
  auto const second = builder.add_after({},
    vkexec::custom_pass(
      vkexec::uses(vkexec::write(buffer, byte_size, byte_size, vkexec::buffer_usage::storage_compute)), record));
  vkexec::queue_ref const queue{ .family_ = default_family };
  auto graph = std::move(builder).build();
  auto execution = vkexec::detail::plan_dag(graph.step_queues_, graph.step_predecessors_, queue);
  REQUIRE(execution);
  auto synchronization = vkexec::detail::plan_resource_sync(*execution, graph.steps_);
  REQUIRE(synchronization);
  REQUIRE(synchronization->dependencies_.empty());
  vkexec::detail::add_resource_dependencies(*execution, *synchronization);
  REQUIRE(execution->batches_.at(first).predecessors_.empty());
  REQUIRE(execution->batches_.at(second).predecessors_.empty());
}


// NOLINTEND(readability-function-cognitive-complexity)
