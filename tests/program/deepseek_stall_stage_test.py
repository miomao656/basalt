#!/usr/bin/env python3
"""The stall report names the layer a DeepSeek prompt read was in when it stopped.

    deepseek_stall_stage_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

The engine's watchdog ends an engine whose request heartbeat stops for `--stall-seconds`. Before this test the report
always said `stage "reading the prompt, from token N"` for DeepSeek, because the model set no stage of its own: that
string is written once when a request starts, so a stall in the last chunk and a stall in the first read the same, and
`0 layers served since the last finished step` is a constant for this model. The read now sets its layer as it goes,
so the report says where it stopped.

The read is frozen with SIGSTOP for longer than the limit (the whole process stops, the watchdog included), then let
go: the watchdog's clock has run past the limit and it ends the engine at once, before the read can finish.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

from batch_stop_test import Engine

READ_TOKENS = 65536   # long enough that the read is still running when the engine is frozen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--stall-seconds", type=int, default=1, help="the engine's --stall-seconds (default 1)")
    ap.add_argument("--start-read", type=float, default=3.0, help="seconds to let the read run before freezing it")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    ids = [5] * READ_TOKENS + [9, 13, 5]
    with tempfile.TemporaryDirectory(prefix="deepseek_stall_") as tmp:
        log = Path(tmp) / "engine.log"
        stalls = Path(tmp) / "stalls"
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "1",
                      "--max-context", "131072", "--spec", "0", "--stall-seconds", str(args.stall_seconds),
                      "--stall-stacks", "--stall-dump", str(stalls), *extra], log)
        frozen = False
        try:
            eng.send("SGEN 0 8 temperature=0 " + ",".join(map(str, ids)))
            time.sleep(args.start_read)             # the read is chunking by now
            os.kill(eng.p.pid, signal.SIGSTOP)      # every thread stops, so the watchdog cannot fire yet
            frozen = True
            time.sleep(args.stall_seconds + 2.0)    # longer than the limit: the heartbeat has stopped for good
            os.kill(eng.p.pid, signal.SIGCONT)
            frozen = False
            deadline = time.time() + 60
            while time.time() < deadline and eng.p.poll() is None:
                time.sleep(0.1)
            code = eng.p.poll()
            if code is None:
                raise AssertionError("the watchdog did not end the engine after the heartbeat stopped")
            text = log.read_text(errors="replace")
            report = [x for x in text.splitlines() if "stall report" in x]
            if not report:
                raise AssertionError(f"no stall report (exit {code}):\n{text[-4000:]}")
            print(report[0].strip(), flush=True)
            if "reading the prompt, layer" not in report[0]:
                raise AssertionError(f"the report does not name the layer of the read: {report[0]}")
            if code != 70:
                raise AssertionError(f"a stall exits 70, not {code}")
            dumps = sorted(stalls.glob("basalt-stall-*.txt")) if stalls.is_dir() else []
            if not dumps:
                raise AssertionError(f"--stall-stacks wrote no dump under {stalls}:\n{text[-3000:]}")
            stacks = dumps[-1].read_text(errors="replace")
            blocks = stacks.count("thread ")
            if blocks < 3:
                raise AssertionError(f"the dump names {blocks} threads, not the engine's threads:\n{stacks[:2000]}")
            if "frames" not in stacks:
                raise AssertionError(f"the dump has no frames:\n{stacks[:2000]}")
            if "did not answer" in stacks:
                raise AssertionError(f"a thread could not answer the dump:\n{stacks[:4000]}")
            print(f"stacks: {blocks} thread blocks in {dumps[-1].name}", flush=True)
            print("deepseek_stall_stage_test: PASS", flush=True)
            return 0
        finally:
            if frozen:
                try:
                    os.kill(eng.p.pid, signal.SIGCONT)
                except OSError:
                    pass
            try:
                eng.stop()
            except Exception:   # noqa: BLE001 - the engine is expected to be gone
                pass


if __name__ == "__main__":
    raise SystemExit(main())
