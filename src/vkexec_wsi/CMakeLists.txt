add_library(vkexec_wsi wsi.cpp)
add_library(vkexec::wsi ALIAS vkexec_wsi)
set_target_properties(vkexec_wsi PROPERTIES EXPORT_NAME wsi)

target_link_libraries(
  vkexec_wsi
  PUBLIC vkexec::vkexec
  PRIVATE "$<BUILD_LOCAL_INTERFACE:vkexec_warnings>" "$<BUILD_LOCAL_INTERFACE:vkexec_private_headers>")
target_include_directories(
  vkexec_wsi ${WARNING_GUARD}
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(vkexec_wsi PUBLIC cxx_std_20)
vkexec_configure_linker(vkexec_wsi)
set_target_properties(
  vkexec_wsi
  PROPERTIES VERSION ${PROJECT_VERSION}
             CXX_EXTENSIONS OFF
             CXX_VISIBILITY_PRESET default
             VISIBILITY_INLINES_HIDDEN YES)

if(PROJECT_IS_TOP_LEVEL
   AND BUILD_TESTING
   AND vkexec_ENABLE_FAULT_TESTING)
  target_compile_definitions(vkexec_wsi PRIVATE VKEXEC_TEST_VULKAN_DISPATCH=1)
endif()
