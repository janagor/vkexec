# Keep the VMA dependency and its implementation inside this example.
if(NOT TARGET GPUOpen::VulkanMemoryAllocator)
  find_package(VulkanMemoryAllocator CONFIG QUIET)
endif()
if(NOT TARGET GPUOpen::VulkanMemoryAllocator)
  cpmaddpackage(
    NAME
    VulkanMemoryAllocator
    GITHUB_REPOSITORY
    "GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator"
    GIT_TAG
    "v3.4.0"
    DOWNLOAD_ONLY
    YES)
endif()

add_executable(vkexec_custom_allocator main.cpp vma_allocator.cpp vma.cpp)
set_source_files_properties(vma.cpp PROPERTIES SKIP_LINTING ON)
target_include_directories(vkexec_custom_allocator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(
  vkexec_custom_allocator PRIVATE vkexec_example_device vkexec::vkexec vkexec::vkexec_options vkexec::vkexec_warnings vkexec_exception_options)
if(TARGET GPUOpen::VulkanMemoryAllocator)
  target_link_libraries(vkexec_custom_allocator PRIVATE GPUOpen::VulkanMemoryAllocator)
else()
  target_include_directories(vkexec_custom_allocator SYSTEM PRIVATE "${VulkanMemoryAllocator_SOURCE_DIR}/include")
endif()
set_target_properties(vkexec_custom_allocator PROPERTIES CXX_SCAN_FOR_MODULES OFF)
vkexec_configure_linker(vkexec_custom_allocator)

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_test(NAME vkexec.examples.custom_allocator COMMAND vkexec_custom_allocator)
  set_tests_properties(vkexec.examples.custom_allocator PROPERTIES TIMEOUT 15)
endif()
