// NOLINTBEGIN(readability-function-cognitive-complexity)

#include "test_helpers.hpp"// IWYU pragma: keep

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <stdexec/execution.hpp>
#include <vkexec/context.hpp>
#include <vkexec/detail/pass_execution.hpp>
#include <vkexec/detail/resource_state_tracker.hpp>
#include <vkexec/error.hpp>// IWYU pragma: keep
#include <vkexec/queue_submit.hpp>// IWYU pragma: keep
#include <vkexec/resource_table.hpp>
#include <vkexec/resource_use.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec_graphics/draw_basic.hpp>
#include <vkexec_graphics/draw_layers.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>
#include <vkexec_graphics/pass.hpp>
#include <vkexec_graphics/submit.hpp>
#include <vkexec_graphics/swapchain.hpp>

#include <vulkan/vulkan_core.h>

#include <concepts>// IWYU pragma: keep
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>// IWYU pragma: keep
#include <type_traits>// IWYU pragma: keep
#include <utility>

namespace {

constexpr float clear_r = 0.1F;
constexpr float clear_g = 0.2F;
constexpr float clear_b = 0.3F;
constexpr float clear_a = 0.4F;
constexpr std::size_t first_step = 0;
constexpr std::size_t second_step = 1;
constexpr std::size_t one_step_count = 1;
constexpr std::size_t two_step_count = 2;
constexpr std::uint32_t vertex_count = 1;
constexpr std::uint32_t one_binding = 1;
constexpr std::uint32_t no_colors = 0;
constexpr std::uint32_t graphics_family = 1;
constexpr std::uint32_t compute_family = 2;
constexpr std::uint32_t sampled_slot = 0;
constexpr VkImageSubresourceRange color_range{
  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
  .baseMipLevel = 0,
  .levelCount = 1,
  .baseArrayLayer = 0,
  .layerCount = 1,
};
constexpr VkImageSubresourceRange depth_range{
  .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
  .baseMipLevel = 0,
  .levelCount = 1,
  .baseArrayLayer = 0,
  .layerCount = 1,
};

[[nodiscard]] auto fake_image(void const *storage) -> VkImage
{ return static_cast<VkImage>(const_cast<void *>(storage)); }// NOLINT(cppcoreguidelines-pro-type-const-cast)
[[nodiscard]] auto fake_buffer(void const *storage) -> VkBuffer
{ return static_cast<VkBuffer>(const_cast<void *>(storage)); }// NOLINT(cppcoreguidelines-pro-type-const-cast)

}// namespace

TEST_CASE("graphics pass infers attachment and mesh uses", "[vkexec][graphics][pass]")
{
  char const color_storage{};
  char const vertex_storage{};
  char const index_storage{};
  auto *const color = fake_image(&color_storage);
  auto *const vertex = fake_buffer(&vertex_storage);
  auto *const index = fake_buffer(&index_storage);
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = color,
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<vkexec::mesh_draw> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vkexec::mesh_draw{ .vertex_buffer_ = vertex, .index_buffer_ = index },
  };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE(
    tracker.use(vkexec::write(color, color_range, vkexec::image_usage::storage_compute), first_step, graphics_family));
  REQUIRE(tracker.use(vkexec::write(vertex, vkexec::buffer_usage::storage_compute), first_step, graphics_family));
  REQUIRE(tracker.use(vkexec::write(index, vkexec::buffer_usage::storage_compute), first_step, graphics_family));
  REQUIRE(step.declare_resources(tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).images_before_.size() == one_step_count);
  REQUIRE(plan.steps_.at(second_step).images_before_.front().dst_access_ == VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
  REQUIRE(plan.steps_.at(second_step).buffers_before_.size() == two_step_count);
  REQUIRE(
    plan.steps_.at(second_step).buffers_before_.at(first_step).dst_access_ == VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
  REQUIRE(plan.steps_.at(second_step).buffers_before_.at(second_step).dst_access_ == VK_ACCESS_2_INDEX_READ_BIT);
}

TEST_CASE("graphics pass infers depth read and write access", "[vkexec][graphics][pass]")
{
  char const depth_storage{};
  auto *const depth = fake_image(&depth_storage);
  vkexec::handles::graphics_pipeline pipe{};
  pipe.cfg_.color_attachment_count_ = no_colors;
  pipe.cfg_.depth_test_ = true;
  pipe.cfg_.depth_write_ = true;
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.depth_ = vkexec::graphics_attachment{ .image_ = depth,
    .range_ = depth_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    .final_layout_ = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::read_write };
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ one_step_count };
  REQUIRE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_before_.front().dst_access_
          == (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
}

TEST_CASE("depth-tested graphics pass requires depth metadata", "[vkexec][graphics][pass]")
{
  vkexec::handles::graphics_pipeline pipe{};
  pipe.cfg_.color_attachment_count_ = no_colors;
  pipe.cfg_.depth_test_ = true;
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = vkexec::graphics_target{},
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  REQUIRE_FALSE(step.has_resource_declarations());
  vkexec::detail::resource_state_tracker tracker{ one_step_count };
  REQUIRE_FALSE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
}

TEST_CASE("graphics descriptors synchronize after compute writes", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  auto *const image = fake_image(&image_storage);
  vkexec::handles::graphics_pipeline pipe{};
  pipe.cfg_.color_attachment_count_ = no_colors;
  pipe.binding_count_ = one_binding;
  pipe.binding_slots_.push_back(sampled_slot);
  pipe.binding_kinds_.push_back(vkexec::resource_kind::sampled_image);
  auto const table = vkexec::bindings(vkexec::resource_binding{ .slot_ = sampled_slot,
    .resource_ =
      vkexec::sampled_image_resource(image, VK_NULL_HANDLE, color_range, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) });
  auto bind = vkexec::bind_graphics(pipe, VK_NULL_HANDLE, table);
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = vkexec::graphics_target{},
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), first_step, compute_family));
  REQUIRE(step.declare_resources(tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_after_.size() == one_step_count);
  REQUIRE(plan.steps_.at(second_step).images_before_.front().dst_access_ == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

TEST_CASE("opaque graphics descriptors require explicit complete resources", "[vkexec][graphics][pass]")
{
  char const storage{};
  auto *const buffer = fake_buffer(&storage);
  vkexec::handles::graphics_pipeline pipe{};
  pipe.binding_count_ = one_binding;
  pipe.cfg_.color_attachment_count_ = no_colors;
  auto const raw = vkexec::bind_graphics(pipe);
  vkexec::detail::graphics_pass_step<std::uint32_t> const missing{ .target_ = {}, .bind_ = raw, .draw_ = vertex_count };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE_FALSE(vkexec::detail::declare_step_resources(
    missing, tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }, false));
  REQUIRE(tracker.use(vkexec::write(buffer, vkexec::buffer_usage::storage_compute), first_step, graphics_family));
  vkexec::detail::graphics_pass_step<std::uint32_t> const declared{ .target_ = {},
    .bind_ = raw.with_resources({}, { vkexec::read(buffer, vkexec::buffer_usage::storage_graphics) }),
    .draw_ = vertex_count };
  REQUIRE(vkexec::detail::declare_step_resources(
    declared, tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }, false));
  auto const plan = std::move(tracker).finish();
  REQUIRE_FALSE(plan.steps_.at(second_step).buffers_before_.empty());
}

TEST_CASE("graphics pass rejects incomplete descriptor metadata", "[vkexec][graphics][pass]")
{
  char const color_storage{};
  vkexec::handles::graphics_pipeline pipe{};
  pipe.binding_count_ = one_binding;
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = fake_image(&color_storage),
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  REQUIRE_FALSE(step.has_resource_declarations());
  vkexec::detail::resource_state_tracker tracker{ one_step_count };
  REQUIRE_FALSE(vkexec::detail::declare_step_resources(
    step, tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }, true));
  REQUIRE_FALSE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
}

TEST_CASE("render-pass final layout becomes the next graph layout", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  auto *const image = fake_image(&image_storage);
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = image,
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
  REQUIRE(
    tracker.use(vkexec::read(image, color_range, vkexec::image_usage::sampled_fragment), second_step, graphics_family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).images_before_.front().old_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

TEST_CASE("graphics pass enters the render pass initial layout", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  auto *const image = fake_image(&image_storage);
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = image,
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    .final_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), first_step, graphics_family));
  REQUIRE(step.declare_resources(tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  auto const &barrier = plan.steps_.at(second_step).images_before_.front();
  REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(barrier.new_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

TEST_CASE("undefined render-pass initial layout leaves its transition implicit", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  auto *const image = fake_image(&image_storage);
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = image,
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ two_step_count };
  REQUIRE(
    tracker.use(vkexec::write(image, color_range, vkexec::image_usage::storage_compute), first_step, graphics_family));
  REQUIRE(step.declare_resources(tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  auto const &barrier = plan.steps_.at(second_step).images_before_.front();
  REQUIRE(barrier.old_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(barrier.new_layout_ == VK_IMAGE_LAYOUT_GENERAL);
  REQUIRE(barrier.dst_access_ == VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
}

TEST_CASE("first attachment use with undefined render-pass layout has no graph transition", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = fake_image(&image_storage),
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  vkexec::detail::resource_state_tracker tracker{ one_step_count };
  REQUIRE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(first_step).images_before_.empty());
}

TEST_CASE("graphics pass requires explicit render-pass attachment layouts", "[vkexec][graphics][pass]")
{
  char const image_storage{};
  vkexec::handles::graphics_pipeline const pipe{};
  auto bind = vkexec::bind_graphics(pipe);
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = fake_image(&image_storage),
    .range_ = color_range,
    .initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .render_pass_initial_layout_ = std::nullopt,
    .final_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target),
    .bind_ = std::move(bind),
    .draw_ = vertex_count,
  };
  REQUIRE_FALSE(step.has_resource_declarations());
  vkexec::detail::resource_state_tracker tracker{ one_step_count };
  REQUIRE_FALSE(step.declare_resources(tracker, first_step, vkexec::queue_ref{ .family_ = graphics_family }));
}

TEST_CASE("present_options carries an extension-neutral pNext chain", "[vkexec][graphics]")
{
  VkPresentIdKHR present_id{};
  present_id.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
  vkexec::present_options const options{ .p_next_ = &present_id };

  REQUIRE(options.p_next_ == &present_id);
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

TEST_CASE("draw | submit yields stop-aware async sender", "[vkexec][graphics][scheduler]")
{
  vkexec::scheduler const sched{ nullptr };
  vkexec::draw_sender const sync{
    .state_ = {},
    .win_ = nullptr,
    .pipeline_ = nullptr,
    .vertex_count_ = 0,
  };
  auto const async_sender = sync | vkexec::submit;

  STATIC_REQUIRE(std::same_as<std::remove_cvref_t<decltype(async_sender)>, vkexec::draw_async_sender>);

  auto const completion = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(async_sender));
  REQUIRE(completion == sched);

  using signatures = vkexec::draw_async_sender::completion_signatures;
  STATIC_REQUIRE(std::same_as<signatures,
    stdexec::
      completion_signatures<stdexec::set_value_t(), stdexec::set_error_t(vkexec::error), stdexec::set_stopped_t()>>);
}

TEST_CASE("draw senders retain runtime after context destruction", "[vkexec][graphics][scheduler][gpu]")
{
  auto ctx = vkexec::test::require_context();
  std::weak_ptr<vkexec::detail::context_state> const runtime = vkexec::detail::context_access::state(*ctx);
  auto sender = stdexec::schedule(ctx->get_scheduler()) | vkexec::draw_closure{};
  auto async_sender = std::move(sender) | vkexec::submit;
  ctx.reset();

  REQUIRE(!runtime.expired());
  auto const completion = stdexec::get_completion_scheduler<stdexec::set_value_t>(stdexec::get_env(async_sender));
  REQUIRE(vkexec::detail::scheduler_access::state(completion).get() == runtime.lock().get());
}

TEST_CASE("graphics attachment final layout leaves other mips unchanged", "[vkexec][graphics][pass]")
{
  constexpr std::uint32_t two_mips = 2;
  constexpr std::uint32_t attachment_mip = 1;
  constexpr std::size_t third_step = 2;
  constexpr std::size_t three_steps = 3;
  char const storage{};
  auto *const image = fake_image(&storage);
  auto whole = color_range;
  whole.levelCount = two_mips;
  auto attachment_range = color_range;
  attachment_range.baseMipLevel = attachment_mip;
  vkexec::handles::graphics_pipeline const pipe{};
  vkexec::graphics_target target{};
  target.colors_.push_back(vkexec::graphics_attachment{ .image_ = image,
    .range_ = attachment_range,
    .render_pass_initial_layout_ = VK_IMAGE_LAYOUT_UNDEFINED,
    .final_layout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    .access_ = vkexec::resource_access::write });
  vkexec::detail::graphics_pass_step<std::uint32_t> const step{
    .target_ = std::move(target), .bind_ = vkexec::bind_graphics(pipe), .draw_ = vertex_count
  };
  vkexec::detail::resource_state_tracker tracker{ three_steps };
  REQUIRE(tracker.use(vkexec::write(image, whole, vkexec::image_usage::storage_compute), first_step, graphics_family));
  REQUIRE(step.declare_resources(tracker, second_step, vkexec::queue_ref{ .family_ = graphics_family }));
  REQUIRE(tracker.use(vkexec::read(image, whole, vkexec::image_usage::sampled_fragment), third_step, graphics_family));
  auto const plan = std::move(tracker).finish();
  REQUIRE(plan.steps_.at(second_step).images_before_.front().range_.baseMipLevel == attachment_mip);
  REQUIRE(plan.steps_.at(third_step).images_before_.size() == two_mips);
  for (auto const &barrier : plan.steps_.at(third_step).images_before_) {
    REQUIRE(barrier.old_layout_
            == (barrier.range_.baseMipLevel == attachment_mip ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                              : VK_IMAGE_LAYOUT_GENERAL));
  }
}

// NOLINTEND(readability-function-cognitive-complexity)
