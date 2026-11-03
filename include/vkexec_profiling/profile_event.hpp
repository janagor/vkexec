#ifndef VKEXEC_PROFILING_PROFILE_EVENT_HPP
#define VKEXEC_PROFILING_PROFILE_EVENT_HPP

#include <cstdint>
#include <string>

namespace vkexec::profiling {

enum class sample_status : std::uint8_t { valid, unavailable, readback_error, invalid_timestamp };

struct profile_event
{
  std::string name_;
  std::uint64_t submission_id_{ 0 };
  std::uint32_t queue_family_{ 0 };
  std::uint32_t region_index_{ 0 };
  double duration_ns_{ 0.0 };
  sample_status status_{ sample_status::unavailable };
  // Present for valid samples; timestamps share a domain only within one submission and queue family.
  std::uint64_t start_tick_{ 0 };
  std::uint32_t timestamp_valid_bits_{ 0 };
  double timestamp_period_ns_{ 0.0 };
};

}// namespace vkexec::profiling

#endif// VKEXEC_PROFILING_PROFILE_EVENT_HPP
