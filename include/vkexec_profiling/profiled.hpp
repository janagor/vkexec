#ifndef VKEXEC_PROFILING_PROFILED_HPP
#define VKEXEC_PROFILING_PROFILED_HPP

#include <vkexec/pass.hpp>
#include <vkexec_profiling/detail/profiled_pass_step.hpp>
#include <vkexec_profiling/profiler.hpp>

#include <string>
#include <type_traits>
#include <utility>

namespace vkexec::profiling {

//! Instruments one recording without adding a submission or dependency.
//! The callable must record outside an active render pass or dynamic rendering scope.
template<class Step>
[[nodiscard]] auto profiled(profiler const &owner, std::string const &name, vkexec::detail::record_closure<Step> pass)
  -> vkexec::detail::record_closure<detail::profiled_pass_step<Step>>
{ return { {}, detail::profiled_pass_step<Step>{ std::move(pass.step_), name, owner } }; }

template<class Step>
[[nodiscard]] auto profiled(profiler const &owner,
  std::string const &name,
  vkexec::detail::record_closure<vkexec::detail::configured_record_step<Step>> pass)
  -> vkexec::detail::record_closure<vkexec::detail::configured_record_step<detail::profiled_pass_step<Step>>>
{
  using profiled_step = detail::profiled_pass_step<Step>;
  return { {}, { profiled_step{ std::move(pass.step_), name, owner }, std::move(pass.step_.sync_) } };
}

}// namespace vkexec::profiling

#endif// VKEXEC_PROFILING_PROFILED_HPP
