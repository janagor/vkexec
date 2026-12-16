include(CMakeDependentOption)
include(CheckCXXCompilerFlag)

macro(vkexec_setup_options)
  option(vkexec_BUILD_CUSTOM_ALLOCATOR_EXAMPLE "Build the VMA custom allocator example" OFF)
  option(vkexec_BUILD_WSI "Build optional Vulkan swapchain senders" OFF)
  option(vkexec_BUILD_BENCHMARKS "Build Vulkan recording and submission benchmarks" OFF)
  option(vkexec_ENABLE_INSTALL_CONSUMER_TEST "Enable installed-package clean-room consumer test" OFF)
  option(VKEXEC_ENABLE_EXCEPTIONS "Enable C++ exceptions for vkexec targets" ON)
  option(vkexec_ENABLE_HARDENING "Enable hardening" ON)
  option(vkexec_ENABLE_COVERAGE "Enable coverage reporting" OFF)
  option(vkexec_ENABLE_SANITIZER_ADDRESS "Enable address sanitizer" OFF)
  option(vkexec_ENABLE_SANITIZER_LEAK "Enable leak sanitizer" OFF)
  option(vkexec_ENABLE_SANITIZER_UNDEFINED "Enable undefined sanitizer" OFF)
  option(vkexec_ENABLE_SANITIZER_THREAD "Enable thread sanitizer" OFF)
  option(vkexec_ENABLE_SANITIZER_MEMORY "Enable memory sanitizer" OFF)
  cmake_dependent_option(
    vkexec_ENABLE_GLOBAL_HARDENING
    "Attempt to push hardening options to built dependencies"
    ON
    vkexec_ENABLE_HARDENING
    OFF)

  if(NOT PROJECT_IS_TOP_LEVEL OR vkexec_PACKAGING_MAINTAINER_MODE)
    option(vkexec_ENABLE_IPO "Enable IPO/LTO" OFF)
    option(vkexec_WARNINGS_AS_ERRORS "Treat Warnings As Errors" OFF)
    option(vkexec_ENABLE_UNITY_BUILD "Enable unity builds" OFF)
    option(vkexec_ENABLE_CLANG_TIDY "Enable clang-tidy" OFF)
    option(vkexec_ENABLE_CPPCHECK "Enable cpp-check analysis" OFF)
    option(vkexec_ENABLE_PCH "Enable precompiled headers" OFF)
    option(vkexec_ENABLE_CACHE "Enable ccache" OFF)
    option(vkexec_BUILD_EXAMPLES "Build example executables" OFF)
  else()
    option(vkexec_ENABLE_IPO "Enable IPO/LTO" ON)
    option(vkexec_WARNINGS_AS_ERRORS "Treat Warnings As Errors" ON)
    option(vkexec_ENABLE_UNITY_BUILD "Enable unity builds" OFF)
    option(vkexec_ENABLE_CLANG_TIDY "Enable clang-tidy" ON)
    option(vkexec_ENABLE_CPPCHECK "Enable cpp-check analysis" ON)
    option(vkexec_ENABLE_PCH "Enable precompiled headers" OFF)
    option(vkexec_ENABLE_CACHE "Enable ccache" ON)
    option(vkexec_BUILD_EXAMPLES "Build example executables" ON)
  endif()

  if(NOT PROJECT_IS_TOP_LEVEL)
    mark_as_advanced(
      vkexec_ENABLE_IPO
      vkexec_WARNINGS_AS_ERRORS
      vkexec_ENABLE_SANITIZER_ADDRESS
      vkexec_ENABLE_SANITIZER_LEAK
      vkexec_ENABLE_SANITIZER_UNDEFINED
      vkexec_ENABLE_SANITIZER_THREAD
      vkexec_ENABLE_SANITIZER_MEMORY
      vkexec_ENABLE_UNITY_BUILD
      vkexec_ENABLE_CLANG_TIDY
      vkexec_ENABLE_CPPCHECK
      vkexec_ENABLE_COVERAGE
      vkexec_ENABLE_PCH
      vkexec_ENABLE_CACHE)
  endif()

endmacro()

macro(vkexec_global_options)
  if(vkexec_ENABLE_IPO)
    include(cmake/InterproceduralOptimization.cmake)
    vkexec_enable_ipo(${vkexec_ENABLE_SANITIZER_ADDRESS})
  endif()

  if(vkexec_ENABLE_HARDENING AND vkexec_ENABLE_GLOBAL_HARDENING)
    include(cmake/Hardening.cmake)
    vkexec_enable_hardening(vkexec_options ON)
  endif()
endmacro()

macro(vkexec_local_options)
  if(PROJECT_IS_TOP_LEVEL)
    include(cmake/StandardProjectSettings.cmake)
  endif()

  add_library(vkexec_warnings INTERFACE)
  add_library(vkexec_options INTERFACE)
  add_library(vkexec_exception_options INTERFACE)

  if(NOT VKEXEC_ENABLE_EXCEPTIONS)
    target_compile_definitions(vkexec_exception_options INTERFACE VKEXEC_EXPECT_NO_EXCEPTIONS=1)
    if(MSVC)
      string(
        REPLACE "/EHsc"
                "/EHs-c-"
                CMAKE_CXX_FLAGS
                "${CMAKE_CXX_FLAGS}")
      target_compile_definitions(vkexec_exception_options INTERFACE _HAS_EXCEPTIONS=0)
    else()
      target_compile_options(vkexec_exception_options INTERFACE -fno-exceptions)
    endif()
  endif()

  include(cmake/CompilerWarnings.cmake)
  vkexec_set_project_warnings(
    vkexec_warnings
    ${vkexec_WARNINGS_AS_ERRORS}
    ""
    ""
    ""
    "")

  include(cmake/Linker.cmake)
  # Must configure each target with linker options, we're avoiding setting it globally for now

  if(NOT EMSCRIPTEN)
    include(cmake/Sanitizers.cmake)
    vkexec_enable_sanitizers(
      vkexec_options
      ${vkexec_ENABLE_SANITIZER_ADDRESS}
      ${vkexec_ENABLE_SANITIZER_LEAK}
      ${vkexec_ENABLE_SANITIZER_UNDEFINED}
      ${vkexec_ENABLE_SANITIZER_THREAD}
      ${vkexec_ENABLE_SANITIZER_MEMORY})
  endif()

  set_target_properties(vkexec_options PROPERTIES UNITY_BUILD ${vkexec_ENABLE_UNITY_BUILD})

  if(vkexec_ENABLE_PCH)
    target_precompile_headers(
      vkexec_options
      INTERFACE
      <vector>
      <string>
      <utility>)
  endif()

  if(vkexec_ENABLE_CACHE)
    include(cmake/Cache.cmake)
    vkexec_enable_cache()
  endif()

  include(cmake/StaticAnalyzers.cmake)
  if(vkexec_ENABLE_CLANG_TIDY)
    vkexec_enable_clang_tidy(vkexec_options ${vkexec_WARNINGS_AS_ERRORS})
  endif()

  if(vkexec_ENABLE_CPPCHECK)
    vkexec_enable_cppcheck(${vkexec_WARNINGS_AS_ERRORS} "" # override cppcheck options
    )
  endif()

  if(vkexec_ENABLE_COVERAGE)
    include(cmake/Tests.cmake)
    vkexec_enable_coverage(vkexec_options)
  endif()

  if(vkexec_WARNINGS_AS_ERRORS)
    check_cxx_compiler_flag("-Wl,--fatal-warnings" LINKER_FATAL_WARNINGS)
    if(LINKER_FATAL_WARNINGS)
      # This is not working consistently, so disabling for now
      # target_link_options(vkexec_options INTERFACE -Wl,--fatal-warnings)
    endif()
  endif()

  if(vkexec_ENABLE_HARDENING AND NOT vkexec_ENABLE_GLOBAL_HARDENING)
    include(cmake/Hardening.cmake)
    vkexec_enable_hardening(vkexec_options OFF)
  endif()

endmacro()
