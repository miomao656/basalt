// src/models/deepseek41/prompt_holder_test.cpp - the one set of short-prompt workspaces: who holds it and the hand-off.
//
// The tier plans room for one set, so one session keeps it between its reads. A session that fails its prompt must give
// the slot back (a slot naming a session whose workspaces are gone is the bug this holds shut); a session about to make
// workspaces of its own takes the set from whoever holds it. No GPU, no pack: the sessions are addresses here.
#include "basalt/models/deepseek41/prompt_holder.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    using basalt::models::deepseek41::ShortPromptSlot;
    ShortPromptSlot slot;
    char first = 0, second = 0, third = 0;   // stand-ins for sessions: only their addresses matter

    check(slot.holder() == nullptr, "a fresh slot holds nobody");
    check(!slot.held_by(&first), "nobody holds it yet");
    check(!slot.held_by(nullptr), "a null session never holds it");

    slot.take(&first);
    check(slot.holder() == &first && slot.held_by(&first), "take names the holder");
    check(!slot.held_by(&second), "another session does not hold it");

    slot.release(&second);
    check(slot.held_by(&first), "a foreign release leaves the holder alone");

    check(slot.steal_from(&first) == nullptr, "stealing from the holder itself names nobody");
    check(slot.held_by(&first), "the holder keeps the set when it steals from itself");
    check(slot.steal_from(&second) == &first, "a steal names the holder that must give the set back");
    check(slot.holder() == nullptr, "the steal frees the slot");

    check(slot.steal_from(&second) == nullptr, "stealing an empty slot names nobody");

    slot.take(&second);
    slot.release(&second);
    check(slot.holder() == nullptr, "release frees the slot");

    slot.release(&third);
    check(slot.holder() == nullptr, "releasing an empty slot is harmless");

    // the invariant the fail path relies on: a session whose prompt failed gives the set back
    slot.take(&third);
    slot.release(&third);
    check(!slot.held_by(&third), "a failed prompt's session no longer holds the set");

    if (failures != 0) {
        std::printf("prompt_holder_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prompt_holder_test: PASS\n");
    return 0;
}
