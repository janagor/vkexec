add_executable(vkexec_compute_comparison_benchmark compute_comparison.cpp)
target_link_libraries(
  vkexec_compute_comparison_benchmark
  PRIVATE vkexec::vkexec
          vkexec_example_device
          vkexec::vkexec_options
          vkexec::vkexec_warnings
          benchmark::benchmark
          benchmark::benchmark_main)
set_target_properties(vkexec_compute_comparison_benchmark PROPERTIES CXX_SCAN_FOR_MODULES OFF)
