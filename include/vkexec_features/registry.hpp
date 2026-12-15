#ifndef VKEXEC_FEATURES_REGISTRY_HPP
#define VKEXEC_FEATURES_REGISTRY_HPP

/**
 * Central list of vkexec registered features.
 *
 * Expand with `VKEXEC_FEATURE_LIST(X)` where `X(name)` is invoked once per feature tag.
 */
#define VKEXEC_FEATURE_LIST(X) X(buffer_device_address)

#endif// VKEXEC_FEATURES_REGISTRY_HPP
