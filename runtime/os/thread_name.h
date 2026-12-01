// Names the calling host thread (visible in debuggers, ETW and per-thread CPU tools). Diagnostic
// only: nothing the title can observe depends on it.
#pragma once

#include <cstdint>

namespace playgta6::os {

void name_this_thread(const wchar_t* name);
// CPU time of the calling thread (cycle-accurate, QueryThreadCycleTime) and of the whole process
// (GetProcessTimes), in ns; 0 where the host has no such counter.
uint64_t this_thread_cpu_ns();
uint64_t process_cpu_ns();
// A handle that lets another thread read the opening thread's CPU time (thread inventory in the boot
// report). 0 where the host has no such counter; close_thread_cpu_probe(0) is a no-op.
uintptr_t open_this_thread_cpu_probe();
uint64_t thread_cpu_ns_from_probe(uintptr_t probe);
void close_thread_cpu_probe(uintptr_t probe);

}  // namespace playgta6::os
