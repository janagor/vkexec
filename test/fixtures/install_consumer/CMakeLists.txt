cmake_minimum_required(VERSION 3.29)

project(vkexec_install_consumer LANGUAGES CXX)

set(CMAKE_DISABLE_FIND_PACKAGE_vk-bootstrap ON)
find_package(vkexec CONFIG REQUIRED)
get_target_property(vkexec_type vkexec::vkexec TYPE)
if(VKEXEC_EXPECT_SHARED)
  if(NOT
     vkexec_type
     STREQUAL
     "SHARED_LIBRARY")
    message(FATAL_ERROR "Expected installed vkexec::vkexec to be SHARED_LIBRARY, got ${vkexec_type}")
  endif()
elseif(
  NOT
  vkexec_type
  STREQUAL
  "STATIC_LIBRARY")
  message(FATAL_ERROR "Expected installed vkexec::vkexec to be STATIC_LIBRARY, got ${vkexec_type}")
endif()
cmake_path(
  IS_PREFIX
  VKEXEC_PREFIX
  "${vkexec_DIR}"
  NORMALIZE
  vkexec_from_test_prefix)
if(NOT vkexec_from_test_prefix)
  message(FATAL_ERROR "vkexec was found outside the relocated test prefix: ${vkexec_DIR}")
endif()

set(vkexec_required_targets vkexec::vkexec)
if(TARGET vkexec::vkexec_graphics OR TARGET vkexec::ext_descriptor_heap)
  message(FATAL_ERROR "Removed graphics or descriptor-heap target in package")
endif()
get_target_property(vkexec_headers vkexec::vkexec INTERFACE_INCLUDE_DIRECTORIES)
foreach(include_directory IN LISTS vkexec_headers)
  foreach(
    removed IN
    ITEMS vkexec_profiling
          vkexec_graphics
          vkexec_extensions
          vkexec/presentation_abort_state.hpp
          vkexec_features
          VkBootstrap.h
          vkexec/context.hpp
          vkexec/device_capabilities.hpp
          vkexec/device_proc.hpp
          vkexec/device_procs.hpp
          vkexec/vulkan_requirements.hpp
          vkexec_vma
          vk_mem_alloc.h
          vkexec/buffer.hpp
          vkexec/factory.hpp
          vkexec/image_view.hpp
          vkexec/resource_allocator.hpp
          vkexec/resources.hpp
          vkexec/sampler.hpp
          vkexec/barrier.hpp
          vkexec/barrier_params.hpp
          vkexec/bind_resources.hpp
          vkexec/compute_pipeline.hpp
          vkexec/copy.hpp
          vkexec/descriptor_schema.hpp
          vkexec/descriptor_strategy.hpp
          vkexec/pipeline.hpp
          vkexec/push.hpp
          vkexec/queue_submit.hpp
          vkexec/detail/submission.hpp
          vkexec/resource_table.hpp
          vkexec/schema_pass.hpp
          vkexec/record_into.hpp
          vkexec/recorded_sequence.hpp
          vkexec/sender.hpp
          vkexec/submit_scope.hpp
          vkexec/sync_wait.hpp
          vkexec/sync_wait_outcome.hpp
          vkexec/vkexec.hpp
          vkexec/pass.hpp
          vkexec/domain.hpp
          vkexec/config.hpp
          vkexec/result.hpp
          vkexec/error_helpers.hpp)
    if(EXISTS "${include_directory}/${removed}")
      message(FATAL_ERROR "Removed header installed: ${removed}")
    endif()
  endforeach()
endforeach()
if(TARGET vkexec::features OR TARGET vk-bootstrap::vk-bootstrap)
  message(FATAL_ERROR "Vulkan setup dependencies leaked into the installed package")
endif()
if(TARGET vkexec::vma OR TARGET GPUOpen::VulkanMemoryAllocator)
  message(FATAL_ERROR "VMA dependency leaked into the installed package")
endif()
file(GLOB package_metadata "${vkexec_DIR}/*.cmake")
foreach(metadata IN LISTS package_metadata)
  file(READ "${metadata}" metadata_contents)
  if(metadata_contents MATCHES
     "VulkanMemoryAllocator|vkexec_vma|vkexec::vma|vk-bootstrap|vkexec_features|vkexec::features")
    message(FATAL_ERROR "Removed dependency in package metadata: ${metadata}")
  endif()
endforeach()
if(VKEXEC_EXPECT_WSI)
  find_package(vkexec CONFIG REQUIRED COMPONENTS wsi)
  list(APPEND vkexec_required_targets vkexec::wsi)
  get_target_property(wsi_links vkexec::wsi INTERFACE_LINK_LIBRARIES)
  list(REMOVE_ITEM wsi_links "$<LINK_ONLY:>")
  if(NOT
     wsi_links
     STREQUAL
     "vkexec::vkexec")
    message(FATAL_ERROR "Unexpected installed WSI dependencies: ${wsi_links}")
  endif()
else()
  find_package(vkexec CONFIG QUIET COMPONENTS wsi)
  if(TARGET vkexec::wsi OR vkexec_FOUND)
    message(FATAL_ERROR "Core-only package unexpectedly provides WSI")
  endif()
  foreach(include_directory IN LISTS vkexec_headers)
    if(EXISTS "${include_directory}/vkexec_wsi")
      message(FATAL_ERROR "Core-only package installed WSI headers")
    endif()
  endforeach()
endif()
get_target_property(core_links vkexec::vkexec INTERFACE_LINK_LIBRARIES)
set(allowed_core_links
    Vulkan::Headers
    "$<LINK_ONLY:Vulkan::Vulkan>"
    STDEXEC::stdexec
    "$<LINK_ONLY:Threads::Threads>"
    "$<LINK_ONLY:>")
foreach(link IN LISTS core_links)
  if(NOT
     link
     IN_LIST
     allowed_core_links)
    message(FATAL_ERROR "Unexpected installed core dependency: ${link}")
  endif()
endforeach()

get_property(
  vkexec_imports
  DIRECTORY
  PROPERTY IMPORTED_TARGETS)
list(
  FILTER
  vkexec_imports
  INCLUDE
  REGEX
  "^vkexec::")
list(SORT vkexec_imports)
set(vkexec_expected_imports ${vkexec_required_targets})
list(SORT vkexec_expected_imports)
if(NOT
   vkexec_imports
   STREQUAL
   vkexec_expected_imports)
  message(FATAL_ERROR "Unexpected installed vkexec targets: ${vkexec_imports}")
endif()

foreach(target IN LISTS vkexec_required_targets)
  if(NOT TARGET ${target})
    message(FATAL_ERROR "Missing installed target: ${target}")
  endif()
  get_target_property(include_directories ${target} INTERFACE_INCLUDE_DIRECTORIES)
  foreach(include_directory IN LISTS include_directories)
    string(FIND "${include_directory}" "${VKEXEC_PREFIX}/" prefix_position)
    if(NOT
       prefix_position
       EQUAL
       -1)
      continue()
    endif()
    foreach(
      forbidden IN
      ITEMS "${VKEXEC_FORBIDDEN_SOURCE}"
            "${VKEXEC_FORBIDDEN_BUILD}"
            "/_deps/"
            "CPM")
      string(FIND "${include_directory}" "${forbidden}" leak_position)
      if(NOT
         leak_position
         EQUAL
         -1)
        message(FATAL_ERROR "Build path leaked from ${target}: ${include_directory}")
      endif()
    endforeach()
  endforeach()
  get_target_property(link_libraries ${target} INTERFACE_LINK_LIBRARIES)
  foreach(link_library IN LISTS link_libraries)
    foreach(
      forbidden IN
      ITEMS "${VKEXEC_FORBIDDEN_SOURCE}"
            "${VKEXEC_FORBIDDEN_BUILD}"
            "/_deps/"
            "CPM")
      string(FIND "${link_library}" "${forbidden}" leak_position)
      if(NOT
         leak_position
         EQUAL
         -1)
        message(FATAL_ERROR "Build path leaked from ${target}: ${link_library}")
      endif()
    endforeach()
  endforeach()
endforeach()
foreach(
  target IN
  ITEMS vkexec::vkexec_options
        vkexec::vkexec_warnings
        vkexec::stdexec
        vkexec::vk-bootstrap
        vkexec::VulkanMemoryAllocator)
  if(TARGET ${target})
    message(FATAL_ERROR "Internal or third-party target leaked: ${target}")
  endif()
endforeach()

get_target_property(vkexec_compile_features vkexec::vkexec INTERFACE_COMPILE_FEATURES)
if(NOT
   "cxx_std_20"
   IN_LIST
   vkexec_compile_features)
  message(FATAL_ERROR "vkexec::vkexec does not export the cxx_std_20 requirement")
endif()

function(vkexec_add_install_consumer name target)
  add_executable(consume_${name} ${name}.cpp)
  set_target_properties(consume_${name} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  target_link_libraries(consume_${name} PRIVATE ${target})
endfunction()

vkexec_add_install_consumer(core vkexec::vkexec)
if(VKEXEC_EXPECT_WSI)
  vkexec_add_install_consumer(wsi vkexec::wsi)
endif()
add_executable(consume_all main.cpp)
set_target_properties(consume_all PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(consume_all PRIVATE ${vkexec_required_targets})

enable_testing()
add_executable(vkexec_install_smoke runtime_smoke.cpp)
set_target_properties(vkexec_install_smoke PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(vkexec_install_smoke PRIVATE vkexec::vkexec)
add_test(NAME vkexec.install_consumer.runtime COMMAND vkexec_install_smoke)
