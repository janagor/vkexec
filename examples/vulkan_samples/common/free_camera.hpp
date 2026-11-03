#ifndef VKEXEC_EXAMPLES_FREE_CAMERA_HPP
#define VKEXEC_EXAMPLES_FREE_CAMERA_HPP

#include <vulkan/vulkan_core.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace vkexec::examples {

inline constexpr float default_camera_far_plane = 4000.0F;

struct camera_data
{
  std::array<float, 4> position_{};
  std::array<float, 4> right_{};
  std::array<float, 4> up_{};
  std::array<float, 4> forward_{};
  std::array<float, 4> projection_{};
};

struct free_camera
{
  std::array<float, 3> position_{};
  float yaw_{ 0.0F };
  float pitch_{ 0.0F };
  float speed_{ 1.0F };
  float far_plane_{ default_camera_far_plane };
  double previous_time_{ 0.0 };
  double previous_x_{ 0.0 };
  double previous_y_{ 0.0 };
  bool dragging_{ false };

  free_camera(std::array<float, 3> initial_position,
    std::array<float, 4> rotation,
    float movement_speed,
    float far_distance = default_camera_far_plane)
    : position_(initial_position), speed_(movement_speed), far_plane_(far_distance)
  {
    float const rotation_x = rotation.at(0);
    float const rotation_y = rotation.at(1);
    float const rotation_z = rotation.at(2);
    float const rotation_w = rotation.at(3);
    float const forward_x = -2.0F * ((rotation_x * rotation_z) + (rotation_w * rotation_y));
    float const forward_y = -2.0F * ((rotation_y * rotation_z) - (rotation_w * rotation_x));
    float const forward_z = -(1.0F - (2.0F * ((rotation_x * rotation_x) + (rotation_y * rotation_y))));
    yaw_ = std::atan2(forward_x, -forward_z);
    pitch_ = std::asin(std::clamp(forward_y, -1.0F, 1.0F));
  }

  auto update(GLFWwindow *window) -> void
  {
    constexpr float mouse_sensitivity = 0.002F;
    constexpr float max_pitch = 1.55F;
    double const now = glfwGetTime();
    float const delta = static_cast<float>(std::clamp(now - previous_time_, 0.0, 0.1));
    previous_time_ = now;
    double cursor_x = 0.0;
    double cursor_y = 0.0;
    glfwGetCursorPos(window, &cursor_x, &cursor_y);
    bool const pressed = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (pressed && dragging_) {
      yaw_ += static_cast<float>(cursor_x - previous_x_) * mouse_sensitivity;
      pitch_ =
        std::clamp(pitch_ - (static_cast<float>(cursor_y - previous_y_) * mouse_sensitivity), -max_pitch, max_pitch);
    }
    dragging_ = pressed;
    previous_x_ = cursor_x;
    previous_y_ = cursor_y;
    float const sine = std::sin(yaw_);
    float const cosine = std::cos(yaw_);
    std::array<float, 3> const forward{ std::cos(pitch_) * sine, std::sin(pitch_), -std::cos(pitch_) * cosine };
    std::array<float, 3> const right{ cosine, 0.0F, sine };
    auto move = [&](int key, std::array<float, 3> const &direction, float sign) -> void {
      if (glfwGetKey(window, key) != GLFW_PRESS) { return; }
      for (std::size_t index = 0; index < position_.size(); ++index) {
        position_.at(index) += direction.at(index) * sign * speed_ * delta;
      }
    };
    move(GLFW_KEY_W, forward, 1.0F);
    move(GLFW_KEY_S, forward, -1.0F);
    move(GLFW_KEY_D, right, 1.0F);
    move(GLFW_KEY_A, right, -1.0F);
    move(GLFW_KEY_E, { 0.0F, 1.0F, 0.0F }, 1.0F);
    move(GLFW_KEY_Q, { 0.0F, 1.0F, 0.0F }, -1.0F);
  }

  [[nodiscard]] auto data(VkExtent2D extent) const -> camera_data
  {
    float const sine = std::sin(yaw_);
    float const cosine = std::cos(yaw_);
    float const pitch_sine = std::sin(pitch_);
    float const pitch_cosine = std::cos(pitch_);
    return camera_data{
      .position_ = { position_.at(0), position_.at(1), position_.at(2), 0.0F },
      .right_ = { cosine, 0.0F, sine, 0.0F },
      .up_ = { -pitch_sine * sine, pitch_cosine, pitch_sine * cosine, 0.0F },
      .forward_ = { pitch_cosine * sine, pitch_sine, -pitch_cosine * cosine, 0.0F },
      .projection_ = { 1.0F, far_plane_, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.0F },
    };
  }
};

}// namespace vkexec::examples

#endif
