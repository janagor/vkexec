#include "linear_execution.hpp"

#include <benchmark/benchmark.h>

#include <cstddef>

namespace {
template<std::size_t dispatches> auto manual_vulkan(benchmark::State &state) -> void
{ vkexec::bench::linear<dispatches>(state, true); }

template<std::size_t dispatches> auto vkexec_sequence(benchmark::State &state) -> void
{ vkexec::bench::linear<dispatches>(state, false); }

BENCHMARK_TEMPLATE(manual_vulkan, 1)->Arg(0)->Arg(1)->ArgName("timestamps")->MeasureProcessCPUTime()->UseRealTime();
BENCHMARK_TEMPLATE(manual_vulkan, 16)->Arg(0)->Arg(1)->ArgName("timestamps")->MeasureProcessCPUTime()->UseRealTime();
BENCHMARK_TEMPLATE(vkexec_sequence, 1)->Arg(0)->Arg(1)->ArgName("timestamps")->MeasureProcessCPUTime()->UseRealTime();
BENCHMARK_TEMPLATE(vkexec_sequence, 16)->Arg(0)->Arg(1)->ArgName("timestamps")->MeasureProcessCPUTime()->UseRealTime();
}// namespace
