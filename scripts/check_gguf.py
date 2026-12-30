"""Standalone Qwen3-8B GGUF, including extensionless blobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_runtime import Server, cli

PROMPT = "The capital of France is"
SPLIT = ["--device", "cuda", "--ordinal", 0, "--second-ordinal", 1, "--split-at", 30]


def check(exe, model, folder):
    ids = cli(exe, "tokenize", model, PROMPT)
    assert ids == [785, 6722, 315, 9625, 374]
    rows = {}
    for name, flags in (("cpu", ["--device", "cpu"]), ("cuda", SPLIT[:4]),
                        ("serial", [*SPLIT[:4], "--batch-size", 1]), ("split", SPLIT)):
        out = folder / name
        stats = cli(exe, "score", model, "--ids", ",".join(map(str, ids[:3])),
                    "--logits", out, *flags)
        if name != "cpu":
            assert stats["device"]["launches"]
        if name == "split":
            assert stats["second_device"]["launches"]
        scores = np.fromfile(out, "<f4")
        assert scores.size == 3 * stats["vocabulary"] and np.isfinite(scores).all()
        rows[name] = hashlib.sha256(out.read_bytes()).hexdigest()
    assert len(set(rows.values())) == 1
    answer = cli(exe, "generate", model, PROMPT, "-n", 5, "--json", *SPLIT)
    assert answer["tokens"] == [12095, 13, 576, 6722, 315]
    return dict(ids=ids, hashes=rows, tokens=answer["tokens"], text=answer["text"])


def resident_greedy(exe, model, folder):
    """Check three native verification rows and one continuation."""
    server = Server(exe)
    call = server.call

    def counters():
        stats = call("stats")["models"]["m"]
        return {key: stats[key] for key in ("result_download_bytes", "launches")}

    def delta(before):
        return {key: value - before[key] for key, value in counters().items()}

    try:
        call("load", model="m", path=str(model), program="native", device="cuda", ordinal=0)
        policy = dict(top_k=1, temperature=0., seed=0)
        root = call("start", model="m", request="root", prompt=PROMPT, **policy)
        call("fork", source="root", request="direct", **policy)
        assert call("decide", request="direct")["token"] == root["token"]
        choices, hashes, steps = [], [], []
        for i in range(4):
            before = counters()
            step = call("advance", request="direct")
            steps.append(delta(before))
            assert not step["stop"]
            choices.append(step["token"])
            path = folder / f"greedy-direct-{i}"
            hashes.append(call("scores", request="direct", path=str(path))["sha256"])
            assert int(np.fromfile(path, "<f4").argmax()) == step["token"]
        assert all(step == steps[0] for step in steps)
        # Fresh direct selection downloads one key, without downloading logits.
        before = counters()
        assert call("decide", request="direct", fresh=True)["token"] == choices[-1]
        direct = delta(before)
        assert direct == dict(result_download_bytes=8, launches=1)
        checks = {}
        for name, cut in (("reject", 1), ("accept", 3)):
            call("fork", source="root", request="branch", **policy)
            assert call("decide", request="branch")["token"] == root["token"]
            proposals = choices[:2]
            if cut == 1:
                proposals[0] ^= 1
            before = counters()
            got = call("verify", request="branch", proposals=proposals, remaining=3)
            measured = delta(before)
            assert got["tokens"] == choices[:cut]
            assert got["pending"] == choices[cut - 1]
            assert got["position"] == len(root["prompt_ids"]) + cut
            # Both paths project all three rows once, even on immediate rejection.
            assert measured["launches"] == steps[0]["launches"]
            assert measured["result_download_bytes"] == 3 * steps[0]["result_download_bytes"]
            path = folder / f"greedy-{name}"
            assert call("scores", request="branch", path=str(path))["sha256"] == hashes[cut - 1]
            assert call("advance", request="branch")["token"] == choices[cut]
            path = folder / f"greedy-{name}-continued"
            assert call("scores", request="branch", path=str(path))["sha256"] == hashes[cut]
            checks[name] = dict(rows=3, kept_rows=cut, **measured)
            call("close", request="branch")
        return dict(tokens=choices, score_hashes=hashes, direct=direct, verification=checks)
    finally:
        server.close()


def resident(exe, model, folder):
    # Native changes activation and KV precision. Check placement invariance
    # exactly, and report the numerical difference against GGUF FP32.
    modes = {}
    scores = {}
    placement = cli(exe, "plan", model, "--positions", 32768, "--gpu-mib", 3072)
    stages = placement["selected"]["stages"]
    assert len(stages) == 2 and len({s["uuid"] for s in stages}) == 2
    assert sum(s["layers"] for s in stages) == 36
    assert all(s["weight_bytes"] <= 3072 << 20 for s in stages)
    assert sum(s["kv_bytes"] for s in stages) == (32768 + 16) * 36 * 1024 * 4
    planned_layers = [s["layers"] for s in stages]
    for name, program, flags in (("reference", "reference", SPLIT[:4]),
                                 ("native", "native", SPLIT[:4]),
                                 ("split", "native", SPLIT),
                                 ("planned", "native", ["--plan-positions", 32768, "--gpu-mib", 3072])):
        path = folder / name
        explicit = [] if name == "planned" else ["--program", program]
        info = cli(exe, "score", model, "--ids", "785,6722,315", "--logits", path,
                   *explicit, *flags)
        values = np.fromfile(path, "<f4").reshape(3, 151936)
        assert np.isfinite(values).all()
        scores[name] = values
        stages = [s for s in (info["device"], info["second_device"]) if s]
        assert len(stages) == (2 if name in ("split", "planned") else 1)
        if name == "planned":
            assert [s["kv_bytes"] // (16 * 1024 * 4) for s in stages] == planned_layers
        counters = {key: sum(s[key] for s in stages) for key in
                    ("activation_upload_bytes", "result_download_bytes", "launches",
                     "projected_weight_bytes", "resident_body_bytes", "attention_launches",
                     "dense_body_launches")}
        assert counters["launches"] == 7 * 36 + 1
        if program == "native":
            assert all(s["resident_body_bytes"] and s["dense_stage_panels"] == 1 for s in stages)
            assert counters["attention_launches"] == 36
            assert counters["dense_body_launches"] == 12 * 36 + len(stages)
            assert sum(s["kv_bytes"] for s in stages) == 36 * 16 * 1024 * 4
            assert counters["activation_upload_bytes"] < modes["reference"]["activation_upload_bytes"]
            assert counters["projected_weight_bytes"] == modes["reference"]["projected_weight_bytes"]
        else:
            assert not counters["resident_body_bytes"] and not counters["dense_body_launches"]
        modes[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           winners=values.argmax(1).tolist(), **counters,
                           workspace=[s["dense_workspace_bytes"] for s in stages],
                           pages=[s["kv_bytes"] for s in stages])
    np.testing.assert_array_equal(scores["native"].view("u4"), scores["split"].view("u4"))
    np.testing.assert_array_equal(scores["native"].view("u4"), scores["planned"].view("u4"))
    error = scores["native"].astype("f8") - scores["reference"]
    hits = scores["reference"].argmax(1) == scores["native"].argmax(1)
    return dict(greedy=resident_greedy(exe, model, folder), modes=modes, planned_layers=planned_layers,
                score_lanes=int(error.size), top_id_matches=int(hits.sum()),
                mean_absolute_error=float(abs(error).mean()), maximum_absolute_error=float(abs(error).max()),
                rms_error=float(np.sqrt(np.mean(error**2))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/release/draconitic"))
    parser.add_argument("--resident", action="store_true",
                        help="compare the opt-in native BF16 CUDA program with reference GGUF")
    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    with TemporaryDirectory() as td:
        run = resident if args.resident else check
        print(json.dumps(run(args.exe, args.model, Path(td)), indent=2))
