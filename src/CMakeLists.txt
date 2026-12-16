add_library(vkexec_private_headers INTERFACE)
target_include_directories(vkexec_private_headers INTERFACE "${PROJECT_SOURCE_DIR}/src")

add_subdirectory(vkexec)

set(vkexec_compiled_targets vkexec)
if(vkexec_BUILD_WSI)
  add_subdirectory(vkexec_wsi)
  list(APPEND vkexec_compiled_targets vkexec_wsi)
endif()
if(WIN32 AND BUILD_SHARED_LIBS)
  set_target_properties(${vkexec_compiled_targets} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
foreach(vkexec_target IN LISTS vkexec_compiled_targets)
  set_target_properties(${vkexec_target} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  target_link_libraries(${vkexec_target} PRIVATE "$<BUILD_LOCAL_INTERFACE:vkexec_exception_options>"
                                                 "$<BUILD_LOCAL_INTERFACE:vkexec_options>")
endforeach()
