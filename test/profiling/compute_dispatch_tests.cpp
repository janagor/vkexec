#include "compute_fixture.hpp"
#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vkexec/pass.hpp>
#include <vkexec_profiling/profile_event.hpp>
#include <vkexec_profiling/profiled.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <stdexec/execution.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

#include "shaders/compute_dispatch_tests/compute_spirv.hpp"

}// namespace

TEST_CASE("profiled compute dispatch reports a valid GPU sample", "[vkexec][profiling][gpu]")
{
  auto ctx = vkexec::test::require_context();
  auto profiler = vkexec::profiling::profiler::create(ctx.physical_device(), ctx->device());
  REQUIRE(profiler);
  if (!profiler->supported(vkexec::detail::context_access::queue_info(*ctx))) {
    SKIP("compute queue has no timestamp support");
  }
  auto pipeline = vkexec::test::compute_fixture::make(ctx->device(), compute_spirv);
  REQUIRE(pipeline);
  auto dispatch = vkexec::record([handle = (*pipeline)->pipeline_](VkCommandBuffer cmd) -> void {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, handle);
    vkCmdDispatch(cmd, 1, 1, 1);
  });
  auto graph = stdexec::schedule(ctx->get_scheduler()) | vkexec::profiling::profiled(*profiler, "dispatch", dispatch);
  auto outcome = vkexec::test::sync_wait_sender(std::move(graph));
  REQUIRE(vkexec::test::sync_wait_completed(outcome));
  auto events = profiler->take_completed();
  constexpr std::size_t sample_count = 1;
  REQUIRE(events.size() == sample_count);
  REQUIRE(events.front().status_ == vkexec::profiling::sample_status::valid);
}
