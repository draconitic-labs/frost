"""Compare a complete two-model return on the same parked Qwen4 image across engine versions."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

from check_runtime import Server


def measure(exe, model, smol, image, count):
    s = Server(exe)
    rows = []
    try:
        s.call("load", model="small", path=str(smol), device="cuda")
        other = s.call("start", model="small", request="other", prompt="The capital of France is")["token"]
        for _ in range(count):
            assert s.call("ready", request="other")["token"] == other
            with image.open("rb") as parked:
                os.posix_fadvise(parked.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            start = perf_counter_ns()
            s.call("load", model="q", path=str(model), device="cuda", gpu_mib=6144)
            restored = s.call("resume", model="q", request="r", path=str(image))
            ready = s.call("ready", request="r")
            to_ready = (perf_counter_ns()-start)/1e6
            fresh = s.call("decide", request="r", fresh=True)
            following = s.call("advance", request="r")
            until_following = (perf_counter_ns()-start)/1e6
            assert restored["token"] == ready["token"] == fresh["token"] == 11751
            assert following["token"] == 27090
            rows.append(dict(restore_ms=restored["caller_ms"], load_to_ready_ms=to_ready,
                             fresh_ms=fresh["caller_ms"], following_ms=following["caller_ms"],
                             load_through_following_ms=until_following))
            s.call("close", request="r")
            s.call("unload", model="q")
            assert list(s.call("stats")["models"]) == ["small"]
    finally:
        s.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "before", "model", "smol", "scratch", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        image = Path(temp)/"request.state"
        s = Server(args.exe)
        try:
            s.call("load", model="q", path=str(args.model), device="cuda")
            s.call("start", model="q", request="r", prompt="The capital of France is",
                   top_k=50, seed=42, temperature=2.)
            s.call("park", request="r", path=str(image))
        finally:
            s.close()
        rows = {"previous": [], "current": []}
        for name in ("previous", "current", "current", "previous"):
            exe = args.before if name == "previous" else args.exe
            rows[name].append(measure(exe, args.model, args.smol, image, 4))
        summary = {}
        for name, trials in rows.items():
            warm = [row for trial in trials for row in trial[1:]]
            summary[name] = {key: median(r[key] for r in warm) for key in warm[0]}
        args.out.write_text(json.dumps(dict(checkpoint_bytes=image.stat().st_size, summary=summary,
                                            trials=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
