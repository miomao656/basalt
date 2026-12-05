#!/usr/bin/env python3
"""A long cold prompt read beside a second request, in one engine (the shape of #1317).

    deepseek_long_read_soak_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Issue #1317: a 279,027-token cold read on one slot, beside a generating slot, stopped on its last chunk and the 60 s
stall watchdog ended the engine; the read's work was lost and the client's turn with it. This test runs that shape at
two slots and holds the engine to its own watchdog: both requests finish, no stall report is logged, no engine exits
under the run, and the read's progress reaches the prompt.

The prompts are token ids (a read's cost is its length and its routing, not its text): the engine reads them through the
same prompt path either way.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

READ_TOKENS = 270000          # the issue's 279K read, a little smaller so the test fits a 300K context
SHORT_TOKENS = 6000
START_AFTER_S = 6.0           # the second request arrives this long into the read (as in #1317)


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1)

    def wait_ready(self, timeout: float = 900.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the engine exited before READY")
            if line.startswith("READY"):
                return
        raise RuntimeError("the engine did not say READY")

    def send(self, line: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        assert self.p.stdout is not None
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the engine exited under the run")
        return line.rstrip("\n")

    def stop(self) -> None:
        try:
            if self.p.stdin is not None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
        except OSError:
            pass
        try:
            self.p.kill()
        except OSError:
            pass
        self.log.close()


def ids(n: int, seed: int) -> str:
    # a deterministic id stream: the read's work follows its length and routing, not the text
    return ",".join(str(5 + (i * 7 + seed) % 977) for i in range(n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--read-tokens", type=int, default=READ_TOKENS)
    ap.add_argument("--max-context", type=int, default=300000)
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    with tempfile.TemporaryDirectory(prefix="deepseek_soak_") as tmp:
        log = Path(tmp) / "engine.log"
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2", "--kv", "fp8",
                      "--max-context", str(args.max_context), "--spec", "0", *extra], log)
        try:
            eng.wait_ready()
            eng.send("BGEN 0 8 temperature=0 " + ids(args.read_tokens, 1))
            time.sleep(START_AFTER_S)
            eng.send("BGEN 1 8 temperature=0 " + ids(SHORT_TOKENS, 2))
            long_done = short_done = False
            read_reached = 0
            refusals = 0
            deadline = time.time() + 900
            while not (long_done and short_done):
                if time.time() > deadline:
                    raise AssertionError(f"no end after 900 s: read reached {read_reached} of {args.read_tokens}, "
                                         f"long_done={long_done} short_done={short_done}, refusals={refusals}")
                line = eng.read()
                f = line.split()
                if not f:
                    continue
                if f[0] in ("PP", "PL") and len(f) > 1 and f[1].isdigit():
                    read_reached = max(read_reached, int(f[1]))
                elif f[0] == "BADM" and f[1] == "1":
                    pass                                   # slot 1 admitted, its first window feeds the token
                elif f[0] == "BWAIT":
                    refusals += 1                          # a refusal is allowed; recovering from it is the point
                elif f[0] == "BDONE":
                    if f[1] == "0":
                        long_done = True
                    elif f[1] == "1":
                        short_done = True
                elif f[0] == "ERR":
                    raise AssertionError(f"the engine failed a request: {line}")
            code = eng.p.poll()
            if code is not None:
                raise AssertionError(f"the engine exited under the run (code {code}); see the log")
            text = log.read_text(errors="replace")
            if "stall report" in text:
                report = next(x for x in text.splitlines() if "stall report" in x)
                raise AssertionError(f"the watchdog ended the engine under the run: {report}")
            if read_reached < args.read_tokens - 1:
                raise AssertionError(f"the read stopped at {read_reached} of {args.read_tokens} tokens")
            print(f"soak: {args.read_tokens}-token read reached {read_reached}, {refusals} refusal(s), both requests done",
                  flush=True)
            print("deepseek_long_read_soak_test: PASS", flush=True)
            return 0
        finally:
            eng.stop()


if __name__ == "__main__":
    raise SystemExit(main())
