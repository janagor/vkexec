#include <cstdint>
#include <iostream>
#include <stdexec/execution.hpp>
#include <string_view>
#include <vkexec_graphics/draw_basic.hpp>
#include <vkexec_graphics/draw_layers.hpp>
#include <vkexec_graphics/graphics.hpp>
#include <vkexec_graphics/graphics_pipeline_resources.hpp>

#include "glfw_presenter.hpp"
#include "sync_wait_helpers.hpp"
#include "vkexec/context.hpp"

namespace {
constexpr std::uint32_t window_width = 800;
constexpr std::uint32_t window_height = 600;
constexpr std::uint32_t fullscreen_vertices = 3;
constexpr std::uint32_t foreground_vertices = 3;
constexpr float clear_r = 0.05F;
constexpr float clear_g = 0.05F;
constexpr float clear_b = 0.08F;

#include "shaders/layers/background_vert.hpp"

#include "shaders/layers/gradient_frag.hpp"

#include "shaders/layers/foreground_vert.hpp"

#include "shaders/layers/tinted_frag.hpp"
}// namespace

// NOLINTNEXTLINE(bugprone-exception-escape)
static auto run() -> int
{
  auto win = vkexec::examples::glfw_presenter::create(
    { .width_ = window_width, .height_ = window_height, .title_ = "vkexec layers", .validation_layers_ = true });

  vkexec::graphics_pipeline_config background_cfg{};
  background_cfg.clear_r_ = clear_r;
  background_cfg.clear_g_ = clear_g;
  background_cfg.clear_b_ = clear_b;

  auto background = vkexec::examples::sync_wait_value(vkexec::factory::make_graphics_pipeline(
    win.ctx(), win.render_pass(), background_cfg, background_vert, gradient_frag));

  vkexec::graphics_pipeline_config foreground_cfg{};
  foreground_cfg.alpha_blend_ = true;

  auto foreground = vkexec::examples::sync_wait_value(vkexec::factory::make_graphics_pipeline(
    win.ctx(), win.render_pass(), foreground_cfg, foreground_vert, tinted_frag));

  std::cout << "vkexec layers (two graphics pipelines) - close the window to exit\n";

  while (!win.should_close()) {
    win.poll_events();
    vkexec::examples::sync_wait_graph(stdexec::schedule(win.ctx().get_scheduler())
                                      | vkexec::draw_layers(win.target(),
                                        {
                                          { .pipeline_ = &background, .vertex_count_ = fullscreen_vertices },
                                          { .pipeline_ = &foreground, .vertex_count_ = foreground_vertices },
                                        }));
  }

  win.wait_idle();
  return 0;
}

auto main() -> int { return vkexec::examples::run_example(run); }
