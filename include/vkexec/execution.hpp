#ifndef VKEXEC_EXECUTION_HPP
#define VKEXEC_EXECUTION_HPP

//! \file
//! Execution umbrella: stdexec scheduler, pass sequences, and borrowable Vulkan handles.
//!
//! Prefer this for embedders that borrow a device and queue and record with `record`.

#include <vkexec/domain.hpp>
#include <vkexec/error.hpp>
#include <vkexec/error_helpers.hpp>
#include <vkexec/pass.hpp>
#include <vkexec/queue_context.hpp>
#include <vkexec/result.hpp>
#include <vkexec/scheduler.hpp>
#include <vkexec/submission_options.hpp>

namespace vkexec {}// namespace vkexec

#endif// VKEXEC_EXECUTION_HPP
