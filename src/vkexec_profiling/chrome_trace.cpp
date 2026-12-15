#include <vkexec_profiling/chrome_trace.hpp>

#include <vkexec/error.hpp>
#include <vkexec/result.hpp>
#include <vkexec_profiling/profile_event.hpp>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <span>
#include <sstream>
#include <string_view>

namespace vkexec::profiling {
namespace {
  constexpr double nanoseconds_per_microsecond = 1'000.0;
  constexpr std::uint32_t json_control_limit = 0x20;
  constexpr std::uint32_t counter_bits = std::numeric_limits<std::uint64_t>::digits;
  constexpr std::uint32_t ascii_limit = 0x7f;
  constexpr std::uint32_t continuation_min = 0x80;
  constexpr std::uint32_t continuation_max = 0xbf;
  constexpr std::uint32_t two_byte_min = 0xc2;
  constexpr std::uint32_t two_byte_max = 0xdf;
  constexpr std::uint32_t three_byte_first = 0xe0;
  constexpr std::uint32_t three_byte_first_min = 0xa0;
  constexpr std::uint32_t three_byte_middle_min = 0xe1;
  constexpr std::uint32_t three_byte_middle_max = 0xec;
  constexpr std::uint32_t three_byte_surrogate = 0xed;
  constexpr std::uint32_t three_byte_surrogate_max = 0x9f;
  constexpr std::uint32_t three_byte_last_min = 0xee;
  constexpr std::uint32_t three_byte_last_max = 0xef;
  constexpr std::uint32_t four_byte_first = 0xf0;
  constexpr std::uint32_t four_byte_first_min = 0x90;
  constexpr std::uint32_t four_byte_middle_min = 0xf1;
  constexpr std::uint32_t four_byte_middle_max = 0xf3;
  constexpr std::uint32_t four_byte_last = 0xf4;
  constexpr std::uint32_t four_byte_last_max = 0x8f;
  constexpr std::uint32_t hex_radix = 16;
  constexpr std::string_view hex_digits = "0123456789abcdef";

  [[nodiscard]] auto
    classify_utf8_lead(std::uint32_t byte, std::uint32_t &remaining, std::uint32_t &lower, std::uint32_t &upper) -> bool
  {
    if (byte >= two_byte_min && byte <= two_byte_max) {
      remaining = 1;
    } else if (byte == three_byte_first) {
      remaining = 2;
      lower = three_byte_first_min;
    } else if ((byte >= three_byte_middle_min && byte <= three_byte_middle_max)
               || (byte >= three_byte_last_min && byte <= three_byte_last_max)) {
      remaining = 2;
    } else if (byte == three_byte_surrogate) {
      remaining = 2;
      upper = three_byte_surrogate_max;
    } else if (byte == four_byte_first) {
      remaining = 3;
      lower = four_byte_first_min;
    } else if (byte >= four_byte_middle_min && byte <= four_byte_middle_max) {
      remaining = 3;
    } else if (byte == four_byte_last) {
      remaining = 3;
      upper = four_byte_last_max;
    } else {
      return false;
    }
    return true;
  }

  [[nodiscard]] auto valid_utf8(std::string_view value) -> bool
  {
    auto remaining = std::uint32_t{ 0 };
    auto lower = continuation_min;
    auto upper = continuation_max;
    for (auto const character : value) {
      auto const byte = static_cast<unsigned char>(character);
      if (remaining == 0) {
        if (byte <= ascii_limit) { continue; }
        if (!classify_utf8_lead(byte, remaining, lower, upper)) { return false; }
      } else {
        if (byte < lower || byte > upper) { return false; }
        --remaining;
        lower = continuation_min;
        upper = continuation_max;
      }
    }
    return remaining == 0;
  }

  auto write_json_string(std::ostream &output, std::string_view value) -> void
  {
    output.put('"');
    for (auto const character : value) {
      auto const byte = static_cast<unsigned char>(character);
      switch (byte) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (byte < json_control_limit) {
          output << "\\u00" << hex_digits.at(byte / hex_radix) << hex_digits.at(byte % hex_radix);
        } else {
          output.put(character);
        }
      }
    }
    output.put('"');
  }

  [[nodiscard]] auto has_usable_timestamps(profile_event const &event) -> bool
  {
    return event.timestamp_valid_bits_ != 0 && event.timestamp_valid_bits_ <= counter_bits
           && std::isfinite(event.timestamp_period_ns_) && event.timestamp_period_ns_ > 0.0
           && std::isfinite(event.duration_ns_) && event.duration_ns_ >= 0.0;
  }

  [[nodiscard]] auto shares_timestamp_domain(profile_event const &event, profile_event const &origin) -> bool
  {
    return event.submission_id_ == origin.submission_id_ && event.queue_family_ == origin.queue_family_
           && event.timestamp_valid_bits_ == origin.timestamp_valid_bits_
           && event.timestamp_period_ns_ == origin.timestamp_period_ns_;
  }
}// namespace

auto write_chrome_trace(std::ostream &output, std::span<profile_event const> events) -> result<trace_export_result>
{
  auto result = trace_export_result{};
  profile_event const *origin = nullptr;
  for (auto const &event : events) {
    if (event.status_ != sample_status::valid) {
      ++result.omitted_events_;
      continue;
    }
    if (!valid_utf8(event.name_)) { return fail(std::errc::invalid_argument, "trace event name is not UTF-8"); }
    if (!has_usable_timestamps(event)) {
      return fail(std::errc::invalid_argument, "trace contains a valid sample without usable timestamps");
    }
    if (origin == nullptr) {
      origin = &event;
      continue;
    }
    if (!shares_timestamp_domain(event, *origin)) {
      return fail(std::errc::operation_not_supported, "trace events do not share one submission timestamp domain");
    }
    if (event.region_index_ < origin->region_index_) { origin = &event; }
  }

  auto json = std::ostringstream{};
  json.imbue(std::locale::classic());
  json << std::setprecision(std::numeric_limits<double>::max_digits10);
  json << R"({"traceEvents":[)";
  auto first = true;
  for (auto const &event : events) {
    if (event.status_ != sample_status::valid) { continue; }
    auto ticks = event.start_tick_ - origin->start_tick_;
    if (event.timestamp_valid_bits_ < counter_bits) {
      ticks &= (std::uint64_t{ 1 } << event.timestamp_valid_bits_) - 1;
    }
    auto const start_us = static_cast<double>(ticks) * event.timestamp_period_ns_ / nanoseconds_per_microsecond;
    auto const duration_us = event.duration_ns_ / nanoseconds_per_microsecond;
    if (!std::isfinite(start_us) || !std::isfinite(duration_us)) {
      return fail(std::errc::invalid_argument, "trace timestamp conversion overflowed");
    }
    if (!first) { json << ','; }
    first = false;
    json << R"({"name":)";
    write_json_string(json, event.name_);
    json << R"(,"cat":"gpu","ph":"X","pid":1,"tid":)" << event.queue_family_ << R"(,"ts":)" << start_us << R"(,"dur":)"
         << duration_us << R"(,"args":{"queue_family":)" << event.queue_family_ << R"(,"submission_id":)"
         << event.submission_id_ << R"(,"region_index":)" << event.region_index_ << "}}";
  }
  json << "]}";
  output << json.str();
  if (!output) { return fail(std::errc::invalid_argument, "failed to write Chrome trace"); }
  return result;
}

}// namespace vkexec::profiling
