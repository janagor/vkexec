#ifndef VKEXEC_TEST_RECORDING_STEPS_HPP
#define VKEXEC_TEST_RECORDING_STEPS_HPP

#include <vkexec/pass.hpp>

namespace vkexec::test {

template<detail::static_pass_step Step> [[nodiscard]] auto recording_step(Step step) -> detail::record_closure<Step>
{ return { {}, std::move(step) }; }

template<class Record> struct callback_pass_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;

  auto record(queue_context &ctx, VkCommandBuffer cmd) -> status { return record_fn_(ctx, cmd); }
};

template<class Record, class AfterGpu> struct callback_after_gpu_pass_step
{
  VKEXEC_NO_UNIQUE_ADDRESS Record record_fn_;
  VKEXEC_NO_UNIQUE_ADDRESS AfterGpu after_gpu_fn_;

  auto record(queue_context &ctx, VkCommandBuffer cmd) -> status { return record_fn_(ctx, cmd); }

  auto after_gpu() -> decltype(auto) { return after_gpu_fn_(); }
};

template<class Record> [[nodiscard]] auto make_callback_pass_step(Record record)
{ return callback_pass_step<Record>{ .record_fn_ = std::move(record) }; }

template<class Record, class AfterGpu> [[nodiscard]] auto make_callback_pass_step(Record record, AfterGpu after_gpu)
{
  return callback_after_gpu_pass_step<Record, AfterGpu>{ .record_fn_ = std::move(record),
    .after_gpu_fn_ = std::move(after_gpu) };
}

}// namespace vkexec::test

#endif// VKEXEC_TEST_RECORDING_STEPS_HPP
