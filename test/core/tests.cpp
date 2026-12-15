#include <vkexec/queue_context.hpp>
#include <vkexec/scheduler.hpp>

#include <stdexec/execution.hpp>

#include <type_traits>

static_assert(!std::is_copy_constructible_v<vkexec::queue_context>);
static_assert(!std::is_move_constructible_v<vkexec::queue_context>);
static_assert(stdexec::scheduler<vkexec::scheduler>);
