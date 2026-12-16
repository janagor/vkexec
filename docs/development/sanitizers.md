# Sanitizers

Sanitizer instrumentation is opt-in. The default installable build uses compiler hardening flags and needs no sanitizer runtime. Use a dedicated test build and enable `vkexec_ENABLE_SANITIZER_ADDRESS` and `vkexec_ENABLE_SANITIZER_UNDEFINED` for ASan and UBSan, or enable `vkexec_ENABLE_SANITIZER_THREAD` for TSan. The CI workflows enable these modes explicitly for their test lanes.
