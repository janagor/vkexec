#include <array>
#ifndef VKEXEC_EXAMPLES_TRIANGLE_SHADERS_HPP
#define VKEXEC_EXAMPLES_TRIANGLE_SHADERS_HPP

//! \file
//! Embedded SPIR-V shaders for a simple colored triangle (examples / smoke tests).

#include <cstdint>

namespace vkexec::shaders {

//! Vertex shader: hard-coded triangle positions and per-vertex colors.
#include "shaders/triangle_shaders/triangle_vert.hpp"

//! Fragment shader: outputs interpolated vertex color.
#include "shaders/triangle_shaders/triangle_frag.hpp"

}// namespace vkexec::shaders

#endif// VKEXEC_EXAMPLES_TRIANGLE_SHADERS_HPP
