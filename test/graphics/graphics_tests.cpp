#include <vkexec/domain.hpp>
// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"// IWYU pragma: keep

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <stdexec/execution.hpp>
#include <vkexec/context.hpp>
#include <vkexec/error.hpp>// IWYU pragma: keep
#include <vkexec/pass.hpp>
#include <vkexec/queue_submit.hpp>// IWYU pragma: keep
#include <vkexec/scheduler.hpp>
#include <vkexec_graphics/draw.hpp>
#include <vkexec_graphics/draw_layers.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/present.hpp>
#include <vkexec_graphics/presenter.hpp>
#include <vkexec_graphics/swapchain.hpp>

#include <vulkan/vulkan_core.h>

#include <concepts>// IWYU pragma: keep
#include <memory>
#include <optional>// IWYU pragma: keep
#include <type_traits>// IWYU pragma: keep
#include <utility>

namespace {

constexpr float clear_r = 0.1F;
constexpr float clear_g = 0.2F;
constexpr float clear_b = 0.3F;
constexpr float clear_a = 0.4F;
}// namespace


TEST_CASE("present_options carries an extension-neutral pNext chain", "[vkexec][graphics]")
{
  VkPresentIdKHR present_id{};
  present_id.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
  vkexec::present_options const options{ .p_next_ = &present_id };

  REQUIRE(options.p_next_ == &present_id);
}

TEST_CASE("native recordings compose after an independent presentation submission", "[vkexec][graphics]")
{
  using native = decltype(vkexec::record([](VkCommandBuffer /*cmd*/) -> void {}));
  using presentation =
    decltype(stdexec::schedule(std::declval<vkexec::scheduler>()) | vkexec::on_queue(std::declval<vkexec::queue_ref>())
             | std::declval<native>()
             | vkexec::present(std::declval<vkexec::owned::presenter &>(), vkexec::acquired_frame{}));
  using lowered = decltype(stdexec::transform_sender(std::declval<presentation>(), stdexec::env<>{}));
  using direct_followup =
    decltype(stdexec::transform_sender(std::declval<presentation>() | std::declval<native>(), stdexec::env<>{}));
  using lowered_followup =
    decltype(stdexec::transform_sender(std::declval<lowered>() | std::declval<native>(), stdexec::env<>{}));
  STATIC_REQUIRE(std::same_as<direct_followup, lowered_followup>);
  STATIC_REQUIRE(stdexec::sender_in<direct_followup>);
  STATIC_REQUIRE_FALSE(vkexec::detail::is_pass_sequence_sender_v<direct_followup>);
}

TEST_CASE("legacy draw does not establish a recording queue for following adaptors", "[vkexec][graphics]")
{
  using draw_expr =
    decltype(stdexec::schedule(std::declval<vkexec::scheduler>()) | std::declval<vkexec::draw_closure>());
  using after_then = decltype(std::declval<draw_expr>() | stdexec::then([]() noexcept -> void {})
                              | stdexec::then([]() noexcept -> void {}));
  STATIC_REQUIRE(vkexec::vkexec_predecessor<draw_expr>);
  STATIC_REQUIRE(vkexec::vkexec_predecessor<after_then>);
  STATIC_REQUIRE_FALSE(vkexec::detail::record_queue_is_known<draw_expr>());
  STATIC_REQUIRE_FALSE(vkexec::detail::record_queue_is_known<after_then>());
}

TEST_CASE("swapchain create info carries Vulkan create flags", "[vkexec][graphics]")
{
  vkexec::swapchain_create_info const defaults{};
  REQUIRE(defaults.flags_ == 0);

  vkexec::swapchain_create_info configured{};
  configured.flags_ = VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
  REQUIRE(configured.flags_ == VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR);
}

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
TEST_CASE("make_clear_values maps pipeline config to Vulkan clears", "[vkexec][graphics]")
{
  vkexec::graphics_pipeline_config cfg{};
  cfg.clear_r_ = clear_r;
  cfg.clear_g_ = clear_g;
  cfg.clear_b_ = clear_b;
  cfg.clear_a_ = clear_a;

  auto const clears = vkexec::make_clear_values(cfg);

  REQUIRE(clears.at(0).color.float32[0] == Catch::Approx(clear_r));
  REQUIRE(clears.at(0).color.float32[1] == Catch::Approx(clear_g));
  REQUIRE(clears.at(0).color.float32[2] == Catch::Approx(clear_b));
  REQUIRE(clears.at(0).color.float32[3] == Catch::Approx(clear_a));
  REQUIRE(clears.at(1).depthStencil.depth == Catch::Approx(vkexec::depth_clear_value));
  REQUIRE(clears.at(1).depthStencil.stencil == vkexec::stencil_clear_value);
}

TEST_CASE("make_clear_values uses default clear color from config", "[vkexec][graphics]")
{
  vkexec::graphics_pipeline_config const cfg{};
  auto const clears = vkexec::make_clear_values(cfg);

  REQUIRE(clears.at(0).color.float32[0] == Catch::Approx(vkexec::default_clear_r));
  REQUIRE(clears.at(0).color.float32[1] == Catch::Approx(vkexec::default_clear_g));
  REQUIRE(clears.at(0).color.float32[2] == Catch::Approx(vkexec::default_clear_b));
  REQUIRE(clears.at(0).color.float32[3] == Catch::Approx(vkexec::default_clear_a));
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)

TEST_CASE("draw senders advertise only the completion domain", "[vkexec][graphics][scheduler]")
{
  auto check = []<class Sender>() -> void {
    using env = decltype(stdexec::get_env(std::declval<Sender const &>()));
    STATIC_REQUIRE(std::same_as<env, vkexec::detail::domain_env>);
    STATIC_REQUIRE_FALSE(std::invocable<decltype(stdexec::get_completion_scheduler<stdexec::set_value_t>), env>);
    STATIC_REQUIRE(std::same_as<decltype(stdexec::get_domain(env{})), vkexec::domain>);
    STATIC_REQUIRE(std::same_as<typename Sender::completion_signatures,
      stdexec::
        completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(vkexec::error), stdexec::set_stopped_t()>>);
  };
  check.template operator()<vkexec::draw_sender>();
  check.template operator()<vkexec::draw_mesh_sender>();
  check.template operator()<vkexec::draw_layers_sender>();
  check.template operator()<vkexec::draw_bind_sender>();
  check.template operator()<vkexec::draw_mesh_bind_sender>();
}

TEST_CASE("draw senders retain runtime after context destruction", "[vkexec][graphics][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::weak_ptr<vkexec::detail::context_state> const runtime = vkexec::detail::context_access::state(*ctx);
  auto sender = stdexec::schedule(ctx->get_scheduler()) | vkexec::draw_closure{};
  ctx.reset();

  REQUIRE(!runtime.expired());
  REQUIRE(sender.child_.state_.get() == runtime.lock().get());
}


// NOLINTEND(readability-function-cognitive-complexity)
