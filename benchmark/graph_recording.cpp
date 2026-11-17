#include "linear_execution.hpp"
#include <benchmark/benchmark.h>
namespace {
auto manual_vulkan(benchmark::State &state) -> void { vkexec::bench::linear(state, true, false); }
auto vkexec_sequence(benchmark::State &state) -> void { vkexec::bench::linear(state, false, false); }
BENCHMARK(manual_vulkan)->Arg(1)->Arg(16)->Arg(128);
BENCHMARK(vkexec_sequence)->Arg(1)->Arg(16)->Arg(128);
}// namespace
