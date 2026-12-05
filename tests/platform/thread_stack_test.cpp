// tests/platform/thread_stack_test.cpp - the stall report's dump of every thread's stack.
//
// A dump names each thread it asked and the frames of the threads that answered; a thread that cannot take the signal
// is named as unanswered, so the report finishes instead of waiting on it. No GPU, no pack.
#include "basalt/platform/thread_stack.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

int count_of(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
    return n;
}

std::string slurp(const std::string& path) {
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using namespace basalt::platform;
    if (!thread_stacks_supported()) {
        std::printf("thread_stack_test: SKIP - this platform has no thread-stack dump\n");
        return 77;   // the test's SKIP_RETURN_CODE
    }
    check(install_thread_stacks(), "the dump installs its handler");
    check(install_thread_stacks(), "installing it twice is harmless");

    std::atomic<bool> stop{false};
    std::atomic<unsigned long long> spins{0};
    std::vector<std::thread> busy;
    for (int i = 0; i < 3; ++i)
        busy.emplace_back([&] {
            while (!stop.load(std::memory_order_relaxed)) spins.fetch_add(1, std::memory_order_relaxed);
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));   // let them reach the loop

    // every worker answers, so every worker has a block with frames
    const std::string path = "thread_stack_test.txt";
    std::FILE* f = std::fopen(path.c_str(), "w");
    check(f != nullptr, "the dump file opens");
    const int answered = f != nullptr ? dump_thread_stacks(f, 12, 3000) : 0;
    if (f != nullptr) std::fclose(f);
    const std::string text = slurp(path);
    std::remove(path.c_str());
    check(answered >= 3, "every worker thread answered the dump");
    check(count_of(text, "thread ") >= 3, "a block per worker");
    check(count_of(text, " frames\n") >= 3, "a frame count per worker");
    check(count_of(text, "0x") >= 3, "frame addresses were written");
    check(count_of(text, "did not answer") == 0, "no worker was left unanswered");

    // a thread that blocks the signal is named, not waited for: the dump is bounded
    std::atomic<bool> ready{false}, blocked_stop{false};
    std::thread deaf([&] {
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR2);
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
        ready.store(true);
        while (!blocked_stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    });
    while (!ready.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::FILE* f2 = std::fopen(path.c_str(), "w");
    const auto t0 = std::chrono::steady_clock::now();
    const int answered2 = f2 != nullptr ? dump_thread_stacks(f2, 8, 200) : 0;
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (f2 != nullptr) std::fclose(f2);
    const std::string text2 = slurp(path);
    std::remove(path.c_str());
    blocked_stop.store(true);
    deaf.join();
    stop.store(true);
    for (std::thread& t : busy) t.join();

    check(answered2 >= 3, "the workers that can take the signal still answer");
    check(count_of(text2, "did not answer") == 1, "the thread that blocks the signal is named");
    check(took < 2000, "a thread that never answers does not hold the dump past its budget");

    if (failures != 0) {
        std::printf("thread_stack_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("thread_stack_test: PASS\n");
    return 0;
}
