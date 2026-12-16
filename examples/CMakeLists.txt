add_library(vkexec_example_window STATIC glfw_window.cpp graphics_pipeline.cpp)
target_include_directories(vkexec_example_window PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(
  vkexec_example_window
  PUBLIC vkexec::vkexec vkexec_example_memory glfw
  PRIVATE vk-bootstrap::vk-bootstrap
          vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec_exception_options)
set_target_properties(vkexec_example_window PROPERTIES CXX_SCAN_FOR_MODULES OFF)

if(vkexec_BUILD_WSI)
  add_executable(vkexec_wsi_frame wsi_frame.cpp)
  target_link_libraries(
    vkexec_wsi_frame
    PRIVATE vkexec::wsi
            vkexec_example_window
            vkexec::vkexec_options
            vkexec::vkexec_warnings
            vkexec_exception_options)
  set_target_properties(vkexec_wsi_frame PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  vkexec_configure_linker(vkexec_wsi_frame)
endif()

add_subdirectory(extensions)
add_subdirectory(vulkan_samples)

add_executable(compute compute.cpp)
add_executable(compute_execution compute_execution.cpp)
add_executable(sort sort.cpp)
add_executable(passes passes.cpp)
add_executable(spirv spirv.cpp)
add_executable(triangle triangle.cpp)
add_executable(graphics_execution graphics_execution.cpp)
add_executable(particles particles.cpp)
add_executable(layers layers.cpp)
add_executable(mesh mesh.cpp load_gltf_mesh.cpp)

if(vkexec_BUILD_PROFILING)
  add_executable(gpu_profiling gpu_profiling.cpp)
  target_link_libraries(
    gpu_profiling
    PRIVATE vkexec::vkexec_options
            vkexec::vkexec_warnings
            vkexec::vkexec
            vkexec::profiling
            vkexec_example_memory
            vkexec_example_device
            vkexec_exception_options)
  set_target_properties(gpu_profiling PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  vkexec_configure_linker(gpu_profiling)
endif()

target_link_libraries(compute PRIVATE vkexec::vkexec_options vkexec::vkexec_warnings vkexec::vkexec)

target_link_libraries(compute_execution PRIVATE vkexec::vkexec_options vkexec::vkexec_warnings vkexec::vkexec)

target_link_libraries(sort PRIVATE vkexec::vkexec_options vkexec::vkexec_warnings vkexec::vkexec)

target_link_libraries(passes PRIVATE vkexec::vkexec_options vkexec::vkexec_warnings vkexec::vkexec)

target_link_libraries(spirv PRIVATE vkexec::vkexec_options vkexec::vkexec_warnings vkexec::vkexec)

target_link_libraries(
  triangle
  PRIVATE vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec::vkexec
          vkexec_example_window)

target_link_libraries(
  graphics_execution
  PRIVATE vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec::vkexec
          vkexec_example_window)

target_link_libraries(
  particles
  PRIVATE vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec::vkexec
          vkexec_example_window)

target_link_libraries(
  layers
  PRIVATE vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec::vkexec
          vkexec_example_window)

set(vkexec_mesh_gltf "${CMAKE_CURRENT_SOURCE_DIR}/resources/suzanne_blender_monkey/scene.gltf")

target_link_libraries(
  mesh
  PRIVATE vkexec::vkexec_options
          vkexec::vkexec_warnings
          vkexec::vkexec
          vkexec_example_window
          tinygltf::tinygltf)

target_compile_definitions(mesh PRIVATE "VKEXEC_MESH_GLTF_PATH=\"${vkexec_mesh_gltf}\"")

foreach(
  example
  compute
  compute_execution
  sort
  passes
  spirv
  triangle
  graphics_execution
  particles
  layers
  mesh)
  set_target_properties(${example} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  target_link_libraries(${example} PRIVATE vkexec_example_memory vkexec_exception_options)
endforeach()

vkexec_configure_linker(compute)
vkexec_configure_linker(compute_execution)
vkexec_configure_linker(sort)
vkexec_configure_linker(passes)
vkexec_configure_linker(spirv)
vkexec_configure_linker(triangle)
vkexec_configure_linker(graphics_execution)
vkexec_configure_linker(particles)
vkexec_configure_linker(layers)
vkexec_configure_linker(mesh)

foreach(example compute compute_execution sort passes spirv)
  target_link_libraries(${example} PRIVATE vkexec_example_device)
endforeach()
