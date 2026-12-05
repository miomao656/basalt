// tests/model/route_flags_test.cpp - the lossy routing flags' parser: the values it takes, and 0 meaning off.
//
// A flag given without a value is the model's "bare" default (`finish_route_flags` fills it in); a value is the user's
// number, and 0 is off - the plain router, bit for bit - so a config can state "off" instead of omitting the flag. Out
// of range is an error line and exit code 2, as every flag's bad value is. Host only: no GPU, no pack.
#include "basalt/model/route_flags.hpp"

#include "basalt/model/flags.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

/// Parses `words` as a route flag (the first word is the flag) and reports what came out of it.
struct Parsed {
    bool took = false;
    int code = 0;
    basalt::model::RouteFlags flags;
    int index = 0;   // how far the parser consumed
};

Parsed parse(std::vector<std::string> words) {
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    argv.push_back(nullptr);
    Parsed p;
    int i = 0;
    basalt::model::FlagArgs args((int) argv.size() - 1, argv.data(), i);
    p.took = basalt::model::parse_route_flag(argv[0], args, p.flags, p.code);
    p.index = i;
    return p;
}

}  // namespace

int main() {
    using basalt::model::RouteFlags;

    // defaults: both off
    {
        const RouteFlags r;
        check(r.tail_skip == 0 && r.prior == 0.0f, "a fresh RouteFlags is off");
    }

    // --route-tail-skip: bare, a value, 0 (off), and out of range
    {
        const Parsed bare = parse({"--route-tail-skip"});
        check(bare.took && bare.code == 0 && bare.flags.tail_skip == RouteFlags::kTailSkipBare,
              "--route-tail-skip alone is the bare value");
    }
    {
        const Parsed v = parse({"--route-tail-skip", "5"});
        check(v.took && v.code == 0 && v.flags.tail_skip == 5 && v.index == 1, "--route-tail-skip 5 takes R=5");
    }
    {
        const Parsed zero = parse({"--route-tail-skip", "0"});
        check(zero.took && zero.code == 0 && zero.flags.tail_skip == 0, "--route-tail-skip 0 is off");
    }
    {
        const Parsed bad = parse({"--route-tail-skip", "16"});   // the parser's most routed experts is 16: R is k-1
        check(bad.took && bad.code == 2, "--route-tail-skip 16 is refused");
    }
    {
        const Parsed neg = parse({"--route-tail-skip", "-1"});
        check(neg.took && neg.code == 2, "a negative R is refused");
    }
    {
        const Parsed word = parse({"--route-tail-skip", "off"});   // not a number: the flag stays bare
        check(word.took && word.code == 0 && word.flags.tail_skip == RouteFlags::kTailSkipBare && word.index == 0,
              "--route-tail-skip off is a bare flag (the word is not consumed)");
    }

    // --route-prior: bare, a value, 0 (off), and out of range
    {
        const Parsed bare = parse({"--route-prior"});
        check(bare.took && bare.code == 0 && bare.flags.prior == RouteFlags::kPriorBare,
              "--route-prior alone is the bare value");
    }
    {
        const Parsed v = parse({"--route-prior", "0.5"});
        check(v.took && v.code == 0 && v.flags.prior == 0.5f && v.index == 1, "--route-prior 0.5 takes LAMBDA=0.5");
    }
    {
        const Parsed zero = parse({"--route-prior", "0"});
        check(zero.took && zero.code == 0 && zero.flags.prior == 0.0f, "--route-prior 0 is off (the issue's spelling)");
    }
    {
        const Parsed bad = parse({"--route-prior", "17"});
        check(bad.took && bad.code == 2, "--route-prior 17 is refused");
    }
    {
        const Parsed neg = parse({"--route-prior", "-0.5"});
        check(neg.took && neg.code == 2, "a negative LAMBDA is refused");
    }

    // any other flag is not this parser's
    {
        const Parsed other = parse({"--kv", "fp8"});
        check(!other.took && other.index == 0, "another flag is left alone");
    }

    if (failures != 0) {
        std::printf("route_flags_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("route_flags_test: PASS\n");
    return 0;
}
