#ifndef VKEXEC_DETAIL_CAPABILITY_ID_HPP
#define VKEXEC_DETAIL_CAPABILITY_ID_HPP

#include <cstdint>

namespace vkexec::detail {

enum class capability_id : std::uint8_t {
  none,
  buffer_device_address,
  shader_demote_to_helper_invocation,
};

}// namespace vkexec::detail

#endif// VKEXEC_DETAIL_CAPABILITY_ID_HPP
