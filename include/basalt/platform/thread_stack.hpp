// include/basalt/platform/thread_stack.hpp - the stacks of a running process's threads, for the stall report.
//
// A stall is a request whose heartbeat stopped: the engine knows what each part reports of itself, but not where the
// parts are. This dumps every thread's stack at that moment, so one occurrence says which wait it was in. The dump runs
// from the watchdog thread on its way to ending the engine; nothing here is on the request path.
#pragma once

#include <cstdio>

namespace basalt::platform {

/// Whether this build dumps thread stacks (Linux: yes, Windows: not yet - `--stall-stacks` says so at the start).
bool thread_stacks_supported();

/// Installs what a dump needs (the signal a thread answers the dump with); idempotent. False when unsupported.
bool install_thread_stacks();

/// Writes one block per thread of this process to `f`: a `thread <tid>` line and its frames, the threads the caller
/// cannot see inside (`main` is not dumped: it is the caller's). Bounded twice: at most `max_frames` frames a thread,
/// and at most `budget_ms` waiting for the threads to answer, so a thread that cannot run is named as unanswered
/// instead of holding the report. Returns the threads that answered (0 when unsupported).
int dump_thread_stacks(std::FILE* f, int max_frames = 32, int budget_ms = 2000);

}  // namespace basalt::platform
