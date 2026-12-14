#ifndef VKEXEC_DETAIL_STDEXEC_COMPAT_HPP
#define VKEXEC_DETAIL_STDEXEC_COMPAT_HPP

//! \file
//! Quarantined compatibility with the supported NVIDIA/stdexec revision.

#include <stdexec/execution.hpp>

namespace vkexec::detail::stdexec_compat {

// NVIDIA/stdexec implementation detail. Required to preserve the root
// environment semantics of sync_wait.
using root_t = stdexec::__root_t;

// stdexec exposes the expression tag publicly. Examining the child of a
// synchronous continuation still requires the sender-authoring alias.
template<class Sender> using child_of_t = stdexec::__child_of<Sender>;

}// namespace vkexec::detail::stdexec_compat

#endif// VKEXEC_DETAIL_STDEXEC_COMPAT_HPP
