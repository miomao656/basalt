// tests/model/status_test.cpp - what a model's refusal means to the serve engine: which shortage waits, which ends the
// request. A refused prompt chunk answers BWAIT only when the room comes back with a slot end; the workspaces' shortage
// is never cured by one, so waiting on it would hold a request (and its client) on a slot end that cannot help.
//
// The predicates are header-only (model/adapter.hpp): no GPU, no pack.
#include "basalt/model/adapter.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    using basalt::model::Status;
    using basalt::model::is_refused;
    using basalt::model::refusal_waits_for_room;
    using basalt::model::room_returns_with_a_slot;

    // a healthy or failed result is neither refusal kind
    check(!is_refused(Status::Ok) && !is_refused(Status::Error) && !is_refused(Status::NotImplemented),
          "only the two refusal kinds are refusals");
    check(is_refused(Status::Refused) && is_refused(Status::RefusedRoom), "both refusals are refusals");

    // only the KV pool's shortage comes back when another slot ends
    check(!room_returns_with_a_slot(Status::Refused), "the workspaces' shortage waits for no slot end");
    check(room_returns_with_a_slot(Status::RefusedRoom), "the pool's shortage comes back with a slot end");
    check(!room_returns_with_a_slot(Status::Ok), "a healthy result waits for nothing");

    // what the serve engine answers: BWAIT only for the pool's shortage, and only beside another slot
    check(refusal_waits_for_room(Status::RefusedRoom, true), "the pool's shortage beside a slot waits (BWAIT)");
    check(!refusal_waits_for_room(Status::RefusedRoom, false), "the pool's shortage alone ends the request (ERR)");
    check(!refusal_waits_for_room(Status::Refused, true), "the workspaces' shortage never waits (ERR)");
    check(!refusal_waits_for_room(Status::Refused, false), "the workspaces' shortage alone ends the request (ERR)");
    check(!refusal_waits_for_room(Status::Error, true), "a failed session never waits");

    if (failures != 0) {
        std::printf("status_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("status_test: PASS\n");
    return 0;
}
