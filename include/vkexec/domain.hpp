#ifndef VKEXEC_DOMAIN_HPP
#define VKEXEC_DOMAIN_HPP

#include <stdexec/execution.hpp>

#include <utility>

namespace vkexec {

//! Lowers Vulkan recording expressions. All other algorithms use stdexec's default domain.
struct domain : stdexec::default_domain
{
  using stdexec::default_domain::transform_sender;

  template<class Sender, class Env>
    requires requires(Sender &&sender, Env const &env) { lower_recording(std::forward<Sender>(sender), env); }
  [[nodiscard]] static auto transform_sender(stdexec::set_value_t /*tag*/, Sender &&sender, Env const &env)
    -> decltype(lower_recording(std::forward<Sender>(sender), env))
  { return lower_recording(std::forward<Sender>(sender), env); }
};

}// namespace vkexec

#endif// VKEXEC_DOMAIN_HPP
