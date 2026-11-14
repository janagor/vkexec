// NOLINTBEGIN(readability-function-cognitive-complexity)

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <span>
#include <stdexec/execution.hpp>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "pass_detail_test_support.hpp"
#include "vkexec/barrier_params.hpp"
#include "vkexec/detail/pass_execution.hpp"
#include "vkexec/detail/pass_graph_submit.hpp"
#include "vkexec/detail/pass_lowering.hpp"
#include "vkexec/detail/pass_steps.hpp"
#include "vkexec/detail/pass_types.hpp"
#include "vkexec/detail/resource_state_tracker.hpp"
#include "vkexec/detail/resource_state_tracker_helpers.hpp"
#include "vkexec/detail/sender_expr.hpp"
#include "vkexec/pass.hpp"
#include "vkexec/pipeline.hpp"
#include "vkexec/queue_submit.hpp"
#include "vkexec/resource_use.hpp"
#include "vkexec/result.hpp"
#include "vkexec/scheduler.hpp"
#include "vkexec/submit_scope.hpp"

namespace vkexec {
class context;
}// namespace vkexec

TEST_CASE("storage_bindings_equal compares buffer bindings", "[vkexec][pass]")
{
  using vkexec::detail::storage_bindings_equal;

  char buffer_left{};
  char buffer_right{};
  vkexec::storage_binding const left_binding{
    .buffer_ = fake_buffer(&buffer_left), .byte_size_ = byte_size, .binding_ = 0
  };
  vkexec::storage_binding const right_binding{
    .buffer_ = fake_buffer(&buffer_right),
    .byte_size_ = byte_size,
    .binding_ = 0,
  };
  vkexec::storage_binding const left_copy = left_binding;

  REQUIRE(storage_bindings_equal(std::span{ &left_binding, 1 }, std::span{ &left_copy, 1 }));
  REQUIRE_FALSE(storage_bindings_equal(std::span{ &left_binding, 1 }, std::span{ &right_binding, 1 }));
  REQUIRE(
    storage_bindings_equal(std::span<vkexec::storage_binding const>{}, std::span<vkexec::storage_binding const>{}));

  vkexec::storage_binding const diff_binding{
    .buffer_ = left_binding.buffer_,
    .byte_size_ = left_binding.byte_size_,
    .binding_ = 1,
  };
  vkexec::storage_binding const diff_size_binding{
    .buffer_ = left_binding.buffer_,
    .byte_size_ = left_binding.byte_size_ + 1,
    .binding_ = left_binding.binding_,
  };

  REQUIRE_FALSE(storage_bindings_equal(std::span{ &left_binding, 1 }, std::span{ &diff_size_binding, 1 }));
  REQUIRE_FALSE(storage_bindings_equal(std::span{ &left_binding, 1 }, std::span{ &diff_binding, 1 }));

  std::array const bindings{ left_binding, right_binding };
  std::array const bindings_reordered{ right_binding, left_binding };
  REQUIRE_FALSE(storage_bindings_equal(std::span{ bindings }, std::span{ bindings_reordered }));
  REQUIRE(storage_bindings_equal(std::span{ bindings }, std::span{ bindings }));
}

TEST_CASE("write_storage_descriptors returns when no buffers are bound", "[vkexec][pass]")
{ vkexec::write_storage_descriptors(VK_NULL_HANDLE, VK_NULL_HANDLE, std::span<vkexec::storage_binding const>{}); }

TEST_CASE("pass batches group adjacent steps by resolved queue", "[vkexec][pass]")
{
  char graphics_storage{};
  char compute_storage{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const graphics{ .queue_ = reinterpret_cast<VkQueue>(&graphics_storage), .family_ = default_family };
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const compute{ .queue_ = reinterpret_cast<VkQueue>(&compute_storage), .family_ = other_family };
  vkexec::queue_affinity const unset{};
  vkexec::queue_affinity const graphics_affinity{ graphics };
  vkexec::queue_affinity const compute_affinity{ compute };

  auto const empty = vkexec::detail::plan_batches({}, graphics);
  REQUIRE(empty.batches_.empty());

  std::array const one{ graphics_affinity };
  auto const one_plan = vkexec::detail::plan_batches(one, graphics);
  REQUIRE(one_plan.batches_.size() == 1);
  REQUIRE(one_plan.batches_.front().first_step_ == 0);
  REQUIRE(one_plan.batches_.front().end_step_ == 1);

  std::array const repeated{ graphics_affinity, graphics_affinity, graphics_affinity };
  auto const repeated_plan = vkexec::detail::plan_batches(repeated, graphics);
  REQUIRE(repeated_plan.batches_.size() == 1);
  REQUIRE(repeated_plan.batches_.front().end_step_ == repeated.size());

  std::array const switch_once{ graphics_affinity, compute_affinity };
  auto const switch_plan = vkexec::detail::plan_batches(switch_once, graphics);
  REQUIRE(switch_plan.batches_.size() == 2);
  REQUIRE(switch_plan.batches_.front().end_step_ == 1);
  REQUIRE(switch_plan.batches_.back().first_step_ == 1);

  std::array const switch_twice{
    graphics_affinity, graphics_affinity, compute_affinity, compute_affinity, graphics_affinity
  };
  auto const three_batches = vkexec::detail::plan_batches(switch_twice, graphics);
  REQUIRE(three_batches.batches_.size() == 3);
  REQUIRE(three_batches.batches_.front().end_step_ == 2);
  REQUIRE(three_batches.batches_.at(1).first_step_ == 2);
  REQUIRE(three_batches.batches_.at(1).end_step_ == 4);
  REQUIRE(three_batches.batches_.back().first_step_ == 4);
  REQUIRE(three_batches.batches_.back().end_step_ == switch_twice.size());

  std::array const defaults{ unset, unset };
  auto const default_plan = vkexec::detail::plan_batches(defaults, graphics);
  REQUIRE(default_plan.batches_.size() == 1);
  REQUIRE(default_plan.batches_.front().queue_.queue_ == graphics.queue_);
  REQUIRE(default_plan.batches_.front().end_step_ == defaults.size());

  std::array const mixed{ unset, compute_affinity, compute_affinity, unset };
  auto const mixed_plan = vkexec::detail::plan_batches(mixed, graphics);
  REQUIRE(mixed_plan.batches_.size() == 3);
  REQUIRE(mixed_plan.batches_.front().queue_.queue_ == graphics.queue_);
  REQUIRE(mixed_plan.batches_.at(1).queue_.queue_ == compute.queue_);
  REQUIRE(mixed_plan.batches_.at(1).first_step_ == 1);
  REQUIRE(mixed_plan.batches_.at(1).end_step_ == 3);
  REQUIRE(mixed_plan.batches_.back().queue_.queue_ == graphics.queue_);
  REQUIRE(mixed_plan.batches_.back().first_step_ == 3);

  auto planned = vkexec::detail::plan_execution(mixed.size(), mixed, graphics);
  REQUIRE(planned.has_value());
  REQUIRE(planned->batches_.size() == mixed_plan.batches_.size());
  REQUIRE_FALSE(vkexec::detail::plan_execution(mixed.size() - 1, mixed, graphics).has_value());
}

TEST_CASE("DAG planner keeps independent branches separate", "[vkexec][pass]")
{
  char first_storage{};
  char second_storage{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const first{ .queue_ = reinterpret_cast<VkQueue>(&first_storage), .family_ = 0 };
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const second{ .queue_ = reinterpret_cast<VkQueue>(&second_storage), .family_ = 1 };
  std::array<vkexec::queue_affinity, dag_step_count> const queues{ first, first, second, first };
  std::array<std::vector<std::size_t>, dag_step_count> const predecessors{
    std::vector<std::size_t>{},
    std::vector<std::size_t>{ first_step },
    std::vector<std::size_t>{ first_step },
    std::vector<std::size_t>{ second_step, second_step + std::size_t{ 1 } },
  };
  auto planned = vkexec::detail::plan_dag(queues, predecessors, first);
  REQUIRE(planned.has_value());
  REQUIRE(planned->batches_.size() == dag_step_count);
  REQUIRE(planned->batches_.at(second_step).predecessors_ == predecessors.at(second_step));
  REQUIRE(planned->batches_.at(second_step + std::size_t{ 1 }).predecessors_
          == predecessors.at(second_step + std::size_t{ 1 }));
  REQUIRE(planned->batches_.back().predecessors_ == predecessors.back());
  REQUIRE(vkexec::detail::terminal_batches(*planned) == std::vector<std::size_t>{ dag_step_count - std::size_t{ 1 } });

  auto invalid = predecessors;
  invalid.at(second_step).push_back(second_step);
  REQUIRE_FALSE(vkexec::detail::plan_dag(queues, invalid, first).has_value());

  invalid = predecessors;
  invalid.at(second_step).push_back(first_step);
  REQUIRE_FALSE(vkexec::detail::plan_dag(queues, invalid, first).has_value());

  invalid = predecessors;
  invalid.back().clear();
  auto independent = vkexec::detail::plan_dag(queues, invalid, first);
  REQUIRE(independent.has_value());
  REQUIRE(vkexec::detail::terminal_batches(*independent).size() == dag_step_count - std::size_t{ 1 });
}

TEST_CASE("partial graph fence creation retains ownership of internal fences", "[vkexec][pass]")
{
  REQUIRE_FALSE(vkexec::detail::is_borrowed_graph_fence(second_step, dag_step_count, true));
  REQUIRE(vkexec::detail::is_borrowed_graph_fence(dag_step_count - std::size_t{ 1 }, dag_step_count, true));
  REQUIRE_FALSE(vkexec::detail::is_borrowed_graph_fence(dag_step_count - std::size_t{ 1 }, dag_step_count, false));
}

TEST_CASE("dynamic pass graph records branch predecessors", "[vkexec][pass]")
{
  vkexec::dynamic_graph_builder builder{ vkexec::scheduler{ nullptr } };
  auto make_step = []() -> decltype(auto) {
    return vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; }));
  };
  auto const root = builder.add_after({}, make_step());
  std::array const root_dependency{ root };
  auto const left = builder.add_after(root_dependency, make_step());
  auto const right = builder.add_after(root_dependency, make_step());
  std::array const join_dependencies{ left, right };
  auto const joined = builder.add_after(join_dependencies, make_step());

  auto graph = std::move(builder).build();
  REQUIRE(joined == dag_step_count - std::size_t{ 1 });
  REQUIRE(graph.step_predecessors_.at(left) == std::vector<std::size_t>{ root });
  REQUIRE(graph.step_predecessors_.at(right) == std::vector<std::size_t>{ root });
  REQUIRE(graph.step_predecessors_.at(joined).size() == pair_step_count);
  REQUIRE(graph.step_predecessors_.at(joined).at(first_step) == left);
  REQUIRE(graph.step_predecessors_.at(joined).at(second_step) == right);
}

TEST_CASE("typed branches join at the next pass", "[vkexec][pass]")
{
  constexpr std::size_t root = 0;
  constexpr std::size_t left_first = 1;
  constexpr std::size_t left_last = 2;
  constexpr std::size_t right = 3;
  constexpr std::size_t joined = 4;
  constexpr std::size_t step_count = 5;
  auto make_step = []() -> decltype(auto) {
    return vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; }));
  };
  auto expression = vkexec::detail::pass_fragment_root{} | make_step()
                    | vkexec::parallel(make_step() | make_step(), make_step()) | make_step();
  auto chain = vkexec::detail::collect_pass_chain(std::move(expression), vkexec::scheduler_env{});
  REQUIRE(chain.step_predecessors_
          == std::vector<std::vector<std::size_t>>{ {}, { root }, { left_first }, { root }, { left_last, right } });
  REQUIRE(chain.frontier_ == std::vector<std::size_t>{ joined });
  STATIC_REQUIRE(std::tuple_size_v<decltype(chain.steps_)> == step_count);
}

TEST_CASE("nested typed branches keep queue affinity scoped", "[vkexec][pass]")
{
  constexpr std::size_t root = 0;
  constexpr std::size_t left = 1;
  constexpr std::size_t nested_first = 2;
  constexpr std::size_t nested_second = 3;
  constexpr std::size_t nested_join = 4;
  constexpr std::size_t right = 5;
  constexpr std::size_t joined = 6;
  char graphics_storage{};
  char compute_storage{};
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const graphics{ .queue_ = reinterpret_cast<VkQueue>(&graphics_storage), .family_ = default_family };
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  vkexec::queue_ref const compute{ .queue_ = reinterpret_cast<VkQueue>(&compute_storage), .family_ = other_family };
  auto make_step = []() -> decltype(auto) {
    return vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; }));
  };
  auto expression =
    vkexec::detail::pass_fragment_root{} | vkexec::on_queue(graphics) | make_step()
    | vkexec::parallel(
      vkexec::on_queue(compute) | make_step() | vkexec::parallel(make_step(), make_step()) | make_step(), make_step())
    | make_step();
  auto chain = vkexec::detail::collect_pass_chain(std::move(expression), vkexec::scheduler_env{});
  REQUIRE(chain.step_predecessors_
          == std::vector<std::vector<std::size_t>>{
            {}, { root }, { left }, { left }, { nested_first, nested_second }, { root }, { nested_join, right } });
  auto expect_queue = [&chain](std::size_t index, vkexec::queue_ref expected) -> void {
    REQUIRE(chain.step_queues_.at(index).has_value());
    REQUIRE(vkexec::detail::same_queue(*chain.step_queues_.at(index), expected));
  };
  expect_queue(root, graphics);
  for (std::size_t index{ left }; index <= nested_join; ++index) { expect_queue(index, compute); }
  expect_queue(right, graphics);
  expect_queue(joined, graphics);
}

TEST_CASE("typed branch lowering materializes a static graph with terminal sinks", "[vkexec][pass]")
{
  constexpr std::size_t root = 0;
  constexpr std::size_t left = 1;
  constexpr std::size_t right = 2;
  constexpr std::size_t step_count = 3;
  auto make_step = []() -> decltype(auto) {
    return vkexec::make_pass_adaptor(vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; }));
  };
  auto expression = vkexec::schedule_sender{} | make_step() | vkexec::parallel(make_step(), make_step());
  auto chain = vkexec::detail::collect_pass_chain(std::move(expression), vkexec::scheduler_env{});
  auto graph = vkexec::detail::materialize_pass_chain(std::move(chain));
  STATIC_REQUIRE(vkexec::detail::is_pass_graph_sender_v<decltype(graph)>);
  STATIC_REQUIRE(std::tuple_size_v<decltype(graph.steps_)> == step_count);
  REQUIRE(graph.step_predecessors_ == std::vector<std::vector<std::size_t>>{ {}, { root }, { root } });
  REQUIRE(graph.step_predecessors_.at(left) == graph.step_predecessors_.at(right));
}

TEST_CASE("resource tracking plans same queue image transitions", "[vkexec][pass]")
{
  char storage{};
  vkexec::detail::resource_state_tracker tracker{ pair_step_count };
  REQUIRE(tracker.use(vkexec::write(fake_image(&storage), color_range, vkexec::image_usage::color_attachment),
    first_step,
    default_family));
  REQUIRE(tracker.use(vkexec::read(fake_image(&storage), color_range, vkexec::image_usage::sampled_fragment),
    second_step,
    default_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_.size() == single_step_count);
  REQUIRE(plan.dependencies_.front().first == first_step);
  REQUIRE(plan.dependencies_.front().second == second_step);
  REQUIRE(plan.steps_.at(first_step).images_before_.size() == 1);
  REQUIRE(plan.steps_.at(first_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_UNDEFINED);
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == 1);
  auto const &barrier = plan.steps_.at(second_step).images_before_.front();
  REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  REQUIRE(barrier.new_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  REQUIRE(barrier.src_access_ == VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
  REQUIRE(barrier.dst_access_ == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
  REQUIRE(barrier.src_queue_family_ == VK_QUEUE_FAMILY_IGNORED);
}

TEST_CASE("buffer readers fan out and a writer joins their frontier", "[vkexec][pass]")
{
  char storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  auto *const buffer = fake_buffer(&storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, default_family));
  REQUIRE(
    tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), second_step, default_family, first_queue));
  REQUIRE(
    tracker.use(vkexec::read(buffer, vkexec::buffer_usage::transfer_source), third_step, default_family, second_queue));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), fourth_step, default_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_
          == std::vector<std::pair<std::size_t, std::size_t>>{ { first_step, second_step },
            { first_step, third_step },
            { second_step, fourth_step },
            { third_step, fourth_step } });
  REQUIRE(plan.steps_.at(fourth_step).buffers_before_.size() == 1);
  auto const &barrier = plan.steps_.at(fourth_step).buffers_before_.front();
  REQUIRE(barrier.src_access_ == (VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));
}

TEST_CASE("first buffer reads form a frontier", "[vkexec][pass]")
{
  char storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  auto *const buffer = fake_buffer(&storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(
    tracker.use(vkexec::read(buffer, vkexec::buffer_usage::uniform_compute), first_step, default_family, first_queue));
  REQUIRE(tracker.use(
    vkexec::read(buffer, vkexec::buffer_usage::uniform_fragment), second_step, default_family, second_queue));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), third_step, default_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(
    plan.dependencies_
    == std::vector<std::pair<std::size_t, std::size_t>>{ { first_step, third_step }, { second_step, third_step } });
}

TEST_CASE("imported image reads in an existing layout form a frontier", "[vkexec][pass]")
{
  char storage{};
  char first_queue_storage{};
  char second_queue_storage{};
  auto *const image = fake_image(&storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const first_queue = reinterpret_cast<VkQueue>(&first_queue_storage);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- opaque test-only queue handle
  auto *const second_queue = reinterpret_cast<VkQueue>(&second_queue_storage);
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(tracker.use(
    vkexec::read(image, color_range, vkexec::image_usage::sampled_compute, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
    first_step,
    default_family,
    first_queue));
  REQUIRE(tracker.use(vkexec::read(image, color_range, vkexec::image_usage::sampled_fragment),
    second_step,
    default_family,
    second_queue));
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), third_step, default_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(
    plan.dependencies_
    == std::vector<std::pair<std::size_t, std::size_t>>{ { first_step, third_step }, { second_step, third_step } });
}

TEST_CASE("image layout change anchors a new read frontier", "[vkexec][pass]")
{
  char storage{};
  auto *const image = fake_image(&storage);
  vkexec::detail::resource_state_tracker tracker{ dag_step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), first_step, default_family));
  REQUIRE(
    tracker.use(vkexec::read(image, color_range, vkexec::image_usage::sampled_compute), second_step, default_family));
  REQUIRE(
    tracker.use(vkexec::read(image, color_range, vkexec::image_usage::sampled_fragment), third_step, default_family));
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), fourth_step, default_family));

  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.dependencies_
          == std::vector<std::pair<std::size_t, std::size_t>>{ { first_step, second_step },
            { second_step, third_step },
            { second_step, fourth_step },
            { third_step, fourth_step } });
  REQUIRE(plan.steps_.at(fourth_step).images_before_.size() == 1);
  REQUIRE(plan.steps_.at(fourth_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}


// NOLINTEND(readability-function-cognitive-complexity)

TEST_CASE("post GPU status failures stop success callbacks in both graph representations", "[vkexec][pass]")
{
  bool skipped = false;
  auto make_failure = [] {
    return vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; },
      []() -> vkexec::status { return vkexec::fail(vkexec::errc::unsupported, "readback failed"); });
  };
  auto make_skipped = [&] {
    return vkexec::detail::make_callback_pass_step(
      [](vkexec::context &, VkCommandBuffer, vkexec::detail::pass_cleanup &) -> vkexec::status { return {}; },
      [&]() -> void { skipped = true; });
  };
  vkexec::status outcome;
  SECTION("static")
  {
    auto steps = std::tuple{ make_failure(), make_skipped() };
    outcome = vkexec::detail::run_after_gpu(steps);
  }
  SECTION("dynamic")
  {
    std::vector<vkexec::detail::dynamic_pass_step> steps;
    steps.emplace_back(make_failure());
    steps.emplace_back(make_skipped());
    outcome = vkexec::detail::run_after_gpu(steps);
  }
  REQUIRE_FALSE(outcome);
  REQUIRE(outcome.error().code_ == vkexec::make_error_code(vkexec::errc::unsupported));
  REQUIRE_FALSE(skipped);
}
