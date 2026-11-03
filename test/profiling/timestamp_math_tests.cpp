#include <catch2/catch_test_macros.hpp>

#include <vkexec_profiling/detail/timestamp_math.hpp>

#include <cstdint>
#include <limits>

TEST_CASE("timestamp subtraction respects the queue family's valid bits", "[vkexec][profiling]")
{
  using vkexec::profiling::detail::duration_ns;
  constexpr std::uint32_t one_bit = 1;
  constexpr std::uint32_t sixteen_bits = 16;
  constexpr std::uint32_t thirty_two_bits = 32;
  constexpr std::uint32_t forty_eight_bits = 48;
  constexpr std::uint32_t sixty_four_bits = 64;
  constexpr float period_ns = 2.0F;
  constexpr double one_tick_duration_ns = 2.0;
  constexpr double three_tick_duration_ns = 6.0;
  constexpr std::uint64_t one_bit_start = 1;
  constexpr std::uint64_t one_bit_end = 0;
  constexpr std::uint64_t sixteen_bit_start = 65534;
  constexpr std::uint64_t sixteen_bit_end = 1;
  constexpr std::uint64_t thirty_two_bit_start = 0xffff'fffeULL;
  constexpr std::uint64_t thirty_two_bit_end = 1;
  constexpr std::uint64_t forty_eight_bit_start = (std::uint64_t{ 1 } << forty_eight_bits) - 2;
  constexpr std::uint64_t forty_eight_bit_end = 1;
  REQUIRE(duration_ns(one_bit_start, one_bit_end, one_bit, period_ns) == one_tick_duration_ns);
  REQUIRE(duration_ns(sixteen_bit_start, sixteen_bit_end, sixteen_bits, period_ns) == three_tick_duration_ns);
  REQUIRE(duration_ns(thirty_two_bit_start, thirty_two_bit_end, thirty_two_bits, period_ns) == three_tick_duration_ns);
  REQUIRE(
    duration_ns(forty_eight_bit_start, forty_eight_bit_end, forty_eight_bits, period_ns) == three_tick_duration_ns);
  REQUIRE(duration_ns(std::numeric_limits<std::uint64_t>::max() - 1, 1, sixty_four_bits, period_ns)
          == three_tick_duration_ns);
  REQUIRE_FALSE(duration_ns(0, 1, 0, 1.0F));
  REQUIRE_FALSE(duration_ns(0, 1, 65, 1.0F));
  REQUIRE_FALSE(duration_ns(0, 1, 64, 0.0F));
}
