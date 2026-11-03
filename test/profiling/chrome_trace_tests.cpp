#include <catch2/catch_test_macros.hpp>

#include <vkexec_profiling/chrome_trace.hpp>
#include <vkexec_profiling/profile_event.hpp>

#include <cstdint>
#include <ios>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
using vkexec::profiling::profile_event;
using vkexec::profiling::sample_status;
using vkexec::profiling::write_chrome_trace;

constexpr std::uint32_t sixteen_bits = 16;
constexpr std::uint32_t thirty_two_bits = 32;
constexpr std::uint32_t sixty_four_bits = std::numeric_limits<std::uint64_t>::digits;
constexpr std::uint32_t first_submission_id = 7;
constexpr std::uint32_t queue_family = 2;
constexpr std::uint64_t first_start_tick = 100;
constexpr std::uint64_t second_start_tick = 3'100;
constexpr std::uint64_t wrap_start_tick = 65'530;
constexpr std::uint64_t later_start_tick = 10;
constexpr std::uint64_t control_start_tick = 42;
constexpr std::uint64_t wrap_offset = 5;
constexpr double short_duration_ns = 1'000.0;
constexpr double long_duration_ns = 2'000.0;
constexpr double unit_duration_ns = 1.0;
constexpr double unit_period_ns = 1.0;
constexpr double double_period_ns = 2.0;
constexpr double wrap_period_ns = 1'000.0;
constexpr unsigned int invalid_utf8_byte = 0xff;
}// namespace

TEST_CASE("Chrome traces retain pass offsets and escape names", "[vkexec][profiling]")
{
  auto const events = std::vector<profile_event>{ { .name_ = "first\n\"pass",
                                                    .submission_id_ = first_submission_id,
                                                    .queue_family_ = queue_family,
                                                    .region_index_ = 0,
                                                    .duration_ns_ = long_duration_ns,
                                                    .status_ = sample_status::valid,
                                                    .start_tick_ = first_start_tick,
                                                    .timestamp_valid_bits_ = thirty_two_bits,
                                                    .timestamp_period_ns_ = unit_period_ns },
    { .name_ = "second",
      .submission_id_ = first_submission_id,
      .queue_family_ = queue_family,
      .region_index_ = 1,
      .duration_ns_ = short_duration_ns,
      .status_ = sample_status::valid,
      .start_tick_ = second_start_tick,
      .timestamp_valid_bits_ = thirty_two_bits,
      .timestamp_period_ns_ = unit_period_ns },
    { .name_ = "missing", .status_ = sample_status::unavailable } };
  auto output = std::ostringstream{};
  auto const exported = write_chrome_trace(output, events);
  REQUIRE(exported);
  CHECK(exported->omitted_events_ == 1);
  CHECK(output.str().find("first\\n\\\"pass") != std::string::npos);
  CHECK(output.str().find("\"ts\":3") != std::string::npos);
  CHECK(output.str().find("\"dur\":2") != std::string::npos);
  CHECK(output.str().find("missing") == std::string::npos);
}

TEST_CASE("Chrome traces reject uncalibrated submissions", "[vkexec][profiling]")
{
  auto const events = std::vector<profile_event>{ { .name_ = "first",
                                                    .submission_id_ = 1,
                                                    .duration_ns_ = unit_duration_ns,
                                                    .status_ = sample_status::valid,
                                                    .timestamp_valid_bits_ = sixty_four_bits,
                                                    .timestamp_period_ns_ = unit_period_ns },
    { .name_ = "second",
      .submission_id_ = 2,
      .duration_ns_ = unit_duration_ns,
      .status_ = sample_status::valid,
      .timestamp_valid_bits_ = sixty_four_bits,
      .timestamp_period_ns_ = unit_period_ns } };
  auto output = std::ostringstream{};
  CHECK_FALSE(write_chrome_trace(output, events));
  CHECK(output.str().empty());
}

TEST_CASE("Chrome traces handle empty and unavailable collections", "[vkexec][profiling]")
{
  auto output = std::ostringstream{};
  auto const empty = std::vector<profile_event>{};
  auto exported = write_chrome_trace(output, empty);
  REQUIRE(exported);
  CHECK(output.str() == "{\"traceEvents\":[]}");
  CHECK(exported->omitted_events_ == 0);
  output.str(std::string{});
  auto const unavailable =
    std::vector<profile_event>{ { .name_ = "unavailable", .status_ = sample_status::unavailable } };
  exported = write_chrome_trace(output, unavailable);
  REQUIRE(exported);
  CHECK(exported->omitted_events_ == 1);
  CHECK(output.str() == "{\"traceEvents\":[]}");
}

TEST_CASE("Chrome traces use recording order across counter wrap", "[vkexec][profiling]")
{
  auto const events = std::vector<profile_event>{ { .name_ = "later",
                                                    .submission_id_ = 1,
                                                    .region_index_ = 1,
                                                    .duration_ns_ = short_duration_ns,
                                                    .status_ = sample_status::valid,
                                                    .start_tick_ = later_start_tick,
                                                    .timestamp_valid_bits_ = sixteen_bits,
                                                    .timestamp_period_ns_ = wrap_period_ns },
    { .name_ = "earlier",
      .submission_id_ = 1,
      .region_index_ = 0,
      .duration_ns_ = short_duration_ns,
      .status_ = sample_status::valid,
      .start_tick_ = wrap_start_tick,
      .timestamp_valid_bits_ = sixteen_bits,
      .timestamp_period_ns_ = wrap_period_ns } };
  auto output = std::ostringstream{};
  REQUIRE(write_chrome_trace(output, events));
  CHECK(output.str().find("\"name\":\"later\"") < output.str().find("\"name\":\"earlier\""));
  CHECK(output.str().find("\"ts\":16") != std::string::npos);
  CHECK(output.str().find("\"ts\":0") != std::string::npos);
}

TEST_CASE("Chrome traces reject incompatible and malformed samples without writing", "[vkexec][profiling]")
{
  auto events = std::vector<profile_event>{ { .name_ = "first",
                                              .submission_id_ = 1,
                                              .duration_ns_ = unit_duration_ns,
                                              .status_ = sample_status::valid,
                                              .timestamp_valid_bits_ = sixty_four_bits,
                                              .timestamp_period_ns_ = unit_period_ns },
    { .name_ = "second",
      .submission_id_ = 1,
      .queue_family_ = 1,
      .duration_ns_ = unit_duration_ns,
      .status_ = sample_status::valid,
      .timestamp_valid_bits_ = sixty_four_bits,
      .timestamp_period_ns_ = unit_period_ns } };
  auto output = std::ostringstream{};
  CHECK_FALSE(write_chrome_trace(output, events));
  CHECK(output.str().empty());
  events.at(1).queue_family_ = 0;
  events.at(1).timestamp_period_ns_ = double_period_ns;
  CHECK_FALSE(write_chrome_trace(output, events));
  events.at(1).timestamp_period_ns_ = unit_period_ns;
  events.at(1).duration_ns_ = -unit_duration_ns;
  CHECK_FALSE(write_chrome_trace(output, events));
  events.at(1).duration_ns_ = unit_duration_ns;
  events.at(1).name_ = std::string(1, static_cast<char>(invalid_utf8_byte));
  CHECK_FALSE(write_chrome_trace(output, events));
  CHECK(output.str().empty());
}

TEST_CASE("Chrome traces report output failures", "[vkexec][profiling]")
{
  auto output = std::ostringstream{};
  output.setstate(std::ios::badbit);
  auto const events = std::vector<profile_event>{};
  CHECK_FALSE(write_chrome_trace(output, events));
}

TEST_CASE("Chrome traces handle a 64-bit timestamp wrap", "[vkexec][profiling]")
{
  auto const events =
    std::vector<profile_event>{ { .name_ = "first",
                                  .region_index_ = 0,
                                  .duration_ns_ = unit_duration_ns,
                                  .status_ = sample_status::valid,
                                  .start_tick_ = std::numeric_limits<std::uint64_t>::max() - wrap_offset,
                                  .timestamp_valid_bits_ = sixty_four_bits,
                                  .timestamp_period_ns_ = wrap_period_ns },
      { .name_ = "second",
        .region_index_ = 1,
        .duration_ns_ = unit_duration_ns,
        .status_ = sample_status::valid,
        .start_tick_ = later_start_tick,
        .timestamp_valid_bits_ = sixty_four_bits,
        .timestamp_period_ns_ = wrap_period_ns } };
  auto output = std::ostringstream{};
  REQUIRE(write_chrome_trace(output, events));
  CHECK(output.str().find("\"ts\":16") != std::string::npos);
}

TEST_CASE("Chrome traces preserve Unicode and escape control characters", "[vkexec][profiling]")
{
  auto const events = std::vector<profile_event>{ { .name_ = "GPU μ\t\\\x01",
    .duration_ns_ = long_duration_ns,
    .status_ = sample_status::valid,
    .start_tick_ = control_start_tick,
    .timestamp_valid_bits_ = thirty_two_bits,
    .timestamp_period_ns_ = unit_period_ns } };
  auto output = std::ostringstream{};
  REQUIRE(write_chrome_trace(output, events));
  CHECK(output.str().find("GPU μ\\t\\\\\\u0001") != std::string::npos);
}
