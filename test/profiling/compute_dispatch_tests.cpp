#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/compute_pipeline.hpp>
#include <vkexec/detail/pass_types.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/pipeline.hpp>
#include <vkexec_profiling/profile_event.hpp>
#include <vkexec_profiling/profiled.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <stdexec/execution.hpp>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace {

constexpr std::string_view compute_glsl = R"(
#version 450
layout(local_size_x = 1) in;
void main() {}
)";
constexpr std::uint32_t local_size = 1;
constexpr std::size_t push_constant_size = 0;

}// namespace

TEST_CASE("profiled compute dispatch reports a valid GPU sample", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(*ctx);
  REQUIRE(profiler);
  if (!profiler->supported(ctx->compute_queue_ref())) { SKIP("compute queue has no timestamp support"); }
  auto pipeline = vkexec::test::sync_wait_value(vkexec::factory::make_compute_pipeline(*ctx,
    compute_glsl,
    vkexec::layout_desc{ .binding_kinds_ = {},
      .binding_slots_ = {},
      .bindings_ = {},
      .push_constant_size_ = push_constant_size,
      .specialization_ = {},
      .local_size_ = { local_size, local_size, local_size } },
    "profiled.comp"));
  auto bind = vkexec::bind_compute(pipeline.resources()).with_resources({}, {});
  auto graph =
    stdexec::schedule(ctx->get_scheduler())
    | vkexec::profiling::profiled(*profiler, "dispatch", vkexec::compute_pass(std::move(bind), vkexec::dispatch{}));
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  auto events = profiler->take_completed();
  constexpr std::size_t sample_count = 1;
  REQUIRE(events.size() == sample_count);
  REQUIRE(events.front().status_ == vkexec::profiling::sample_status::valid);
}
