// src/platform/thread_stack.cpp - see include/basalt/platform/thread_stack.hpp.
//
// Linux: the watchdog thread sends SIGUSR2 to each thread of the process; the handler writes that thread's frames
// straight to the dump's descriptor with write(2) and backtrace_symbols_fd (the only two the signal's context may use:
// no stdio, no malloc). The thread list is /proc/self/task, the same listing the stall report already walks for state D.
#include "basalt/platform/thread_stack.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

#if !defined(_WIN32)
#include <cstdlib>
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace basalt::platform {

#if defined(_WIN32)

// Windows keeps a thread's stack behind a walker (StackWalk64/RtlCaptureStackBackTrace) started from another thread:
// not written yet (#1317's stack dump landed for Linux first). The start says so when the flag is given.
bool thread_stacks_supported() { return false; }
bool install_thread_stacks() { return false; }
int dump_thread_stacks(std::FILE*, int, int) { return 0; }

#else

namespace {

constexpr int kMaxThreads = 1024;   // the engine runs ~300 threads with the CPU expert pool
constexpr int kFrameCap = 64;

/// The dump in progress: the descriptor the handlers write to, the threads expected and which have answered.
struct Dump {
    std::atomic<int> fd{-1};
    std::atomic<int> n{0};
    std::atomic<int> frames{32};
    std::atomic<bool> active{false};
    std::atomic<int32_t> tid[kMaxThreads];
    std::atomic<bool> answered[kMaxThreads];
};

Dump& dump_state() {
    static Dump d;
    return d;
}

// Written with write(2) only: this runs in a signal handler, where stdio and malloc are not re-entrant.
void emit(std::atomic<int>& fd, const char* s) {
    const int f = fd.load(std::memory_order_acquire);
    if (f >= 0) {
        const size_t n = std::strlen(s);
        ssize_t ignored = ::write(f, s, n);
        (void) ignored;
    }
}

extern "C" void on_stack_signal(int) {
    Dump& d = dump_state();
    if (!d.active.load(std::memory_order_acquire)) return;
    const int32_t me = (int32_t) syscall(SYS_gettid);
    int slot = -1;
    const int n = d.n.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i)
        if (d.tid[i].load(std::memory_order_relaxed) == me) { slot = i; break; }
    if (slot < 0) return;   // a thread that appeared after the list was taken: the next dump names it
    void* frames[kFrameCap];
    const int got = backtrace(frames, d.frames.load(std::memory_order_relaxed));
    char head[64];
    std::snprintf(head, sizeof head, "thread %d: %d frames\n", (int) me, got);
    emit(d.fd, head);
    backtrace_symbols_fd(frames, got, d.fd.load(std::memory_order_acquire));
    d.answered[slot].store(true, std::memory_order_release);
}

bool installed() {
    static const bool ok = [] {
        void* warm[kFrameCap];
        (void) backtrace(warm, 1);   // pre-faults the unwinder's own state: the handler must not allocate
        struct sigaction sa{};
        sa.sa_handler = on_stack_signal;
        sigfillset(&sa.sa_mask);     // no other signal runs inside the dump
        if (sigaction(SIGUSR2, &sa, nullptr) != 0) return false;
        return true;
    }();
    return ok;
}

}  // namespace

bool thread_stacks_supported() { return true; }

bool install_thread_stacks() { return installed(); }

int dump_thread_stacks(std::FILE* f, int max_frames, int budget_ms) {
    if (f == nullptr || !installed()) return 0;
    Dump& d = dump_state();
    if (d.active.exchange(true, std::memory_order_acq_rel)) return 0;   // one dump at a time
    std::fflush(f);                                        // what stdio wrote lands before the handlers write
    d.fd.store(fileno(f), std::memory_order_release);
    d.frames.store(max_frames < 1 ? 1 : max_frames > kFrameCap ? kFrameCap : max_frames, std::memory_order_relaxed);

    // the threads to ask: every task but the caller's own (its stack is the one writing this)
    const int32_t me = (int32_t) syscall(SYS_gettid);
    int n = 0;
    if (DIR* dir = opendir("/proc/self/task")) {
        while (dirent* e = readdir(dir)) {
            const char* p = e->d_name;
            if (*p < '0' || *p > '9') continue;
            const int32_t tid = (int32_t) std::strtol(p, nullptr, 10);
            if (tid == me || n >= kMaxThreads) continue;
            d.tid[n].store(tid, std::memory_order_relaxed);
            d.answered[n].store(false, std::memory_order_relaxed);
            ++n;
        }
        closedir(dir);
    }
    d.n.store(n, std::memory_order_release);
    const auto pid = (pid_t) getpid();
    for (int i = 0; i < n; ++i) syscall(SYS_tgkill, pid, (pid_t) d.tid[i].load(std::memory_order_relaxed), SIGUSR2);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budget_ms);
    int answered = 0;
    for (;;) {
        answered = 0;
        for (int i = 0; i < n; ++i) answered += d.answered[i].load(std::memory_order_acquire) ? 1 : 0;
        if (answered == n || std::chrono::steady_clock::now() >= deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // the ones that did not answer: a thread blocked in a kernel wait the signal cannot interrupt
    for (int i = 0; i < n; ++i) {
        if (d.answered[i].load(std::memory_order_acquire)) continue;
        char line[64];
        std::snprintf(line, sizeof line, "thread %d: did not answer\n", (int) d.tid[i].load(std::memory_order_relaxed));
        std::fputs(line, f);
    }
    std::fflush(f);
    d.active.store(false, std::memory_order_release);
    d.fd.store(-1, std::memory_order_release);
    return answered;
}

#endif

}  // namespace basalt::platform
