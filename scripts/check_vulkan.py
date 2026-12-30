"""Exercise complete Qwen4 requests with one routed layer on a distinct Vulkan heap."""
import argparse
import json
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from check_runtime import cli


def check(exe, model, folder, other, intel, alias):
    args = ["score", model, "--program", "native", "--ids", "760,6511,314",
            "--device", "cuda", "--ordinal", "0"]
    routed = ["--vulkan-layers", "8..9", "--vulkan-mib", "32", "--vulkan-ordinal"]
    conflict = run([exe, *args, *routed, str(alias)], capture_output=True, text=True)
    assert conflict.returncode and "already assigned" in conflict.stderr
    ref = folder / "control"
    cli(exe, *args, "--logits", ref)
    control = np.fromfile(ref, "<f4").reshape(3, -1)
    results = {"duplicate_device_rejected": True}
    for mode, ordinal, split in (("host_relay", other, []),
                                  ("three_devices", intel, ["--second-ordinal", 1, "--split-at", 28])):
        path = folder / mode
        info = cli(exe, *args, *split, *routed, ordinal, "--logits", path)
        stats = info["vulkan"]
        total = stats["device_bytes"] + stats["staging_bytes"]
        assert 0 < total <= 32 << 20
        assert stats["host_heap_bytes"] + stats["device_heap_bytes"] == total
        if mode == "three_devices":
            assert stats["host_heap_bytes"] == total
        else:
            assert stats["device_heap_bytes"] >= stats["device_bytes"] > 0
        assert stats["launches"] and stats["evictions"]
        assert not split or info["second_device"]["indexed_launches"]
        scores = np.fromfile(path, "<f4").reshape(control.shape)
        np.testing.assert_array_equal(scores.argmax(1), control.argmax(1))
        np.testing.assert_allclose(scores, control, atol=1e-4, rtol=0.)
        results[mode] = dict(stats=stats, max_abs=float(abs(scores-control).max()),
                             rms=float(np.sqrt(np.mean((scores-control)**2))),
                             winners=scores.argmax(1).tolist())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/release/draconitic"))
    parser.add_argument("--other", type=int, default=1)
    parser.add_argument("--intel", type=int, default=2)
    parser.add_argument("--alias", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    with TemporaryDirectory() as td:
        print(json.dumps(check(args.exe, args.model, Path(td), args.other, args.intel, args.alias), indent=2))
