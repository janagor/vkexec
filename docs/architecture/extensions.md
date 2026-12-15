# Vulkan extensions

Context creation merges baseline device requirements with caller requirements. An adopted context reports the capabilities its embedder enabled.

The `vkexec_features` module provides helpers for selecting supported features. The negotiated Vulkan API version and enabled features determine which Vulkan commands are available.

Applications enable extension features at device creation, resolve extension commands with `vkGetDeviceProcAddr`, and call them from `vkexec::record`. Core and extension commands can share one callback and submission.
