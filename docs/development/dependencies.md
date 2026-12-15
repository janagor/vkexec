# Dependencies

`Dependencies.cmake` pins source dependencies including stdexec and Vulkan-Headers and finds a Vulkan loader. vk-bootstrap is used for device setup by examples, benchmarks, and tests. The core package has no vk-bootstrap dependency. Only the opt-in custom allocator example uses VMA. Its own CMake file pins the VMA revision. Shader compilation is external to the library. Check `Dependencies.cmake` for exact revisions because prose is not the authority for dependency versions.
