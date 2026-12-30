"""Time sustained Qwen4 generation and replay its complete token trace in external llama.cpp."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from bench_strata import Gpu, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "model", "native", "native-bin", "scratch", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--prompt", default="The following is a simple Python implementation of binary search:\n\n```python\n")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--reference", type=Path, help="optional verified CPU generation JSON for the same prompt and length")
    a = p.parse_args()
    gpu = Gpu()
    base = [a.exe, "generate", a.model, a.prompt, "-n", str(a.tokens), "--device", "cuda", "--json"]
    # Fix the independent comparator's inputs before measuring either program.
    if a.reference:
        first = json.loads(a.reference.read_text())
        prompt_ids = json.loads(subprocess.check_output([a.exe, "tokenize", a.model, a.prompt]))
        if prompt_ids != first["prompt_ids"] or (not first["stopped"] and len(first["tokens"]) != a.tokens):
            raise ValueError("wrong reference prompt or generation length")
    else:
        first = json.loads(subprocess.check_output(base))
    prompt, generated = first["prompt_ids"], first["tokens"]
    if len(generated) < 2:
        raise ValueError("the prompt stopped before the first following token")
    trace = prompt + generated[:-1]
    body = a.model if a.model.is_file() else next(a.model.glob("*-00001-of-00002.gguf"))
    settings = {
        "engine_6g": 6144, "native_last5": r"blk\.([0-9]|[12][0-9]|3[0-4])\.ffn_.*_exps\.weight$",
        "engine_10g": 10240, "native_last19": r"blk\.([0-9]|1[0-9]|20)\.ffn_.*_exps\.weight$",
    }
    records = {k: [] for k in settings}
    def record(mode):
        setting = settings[mode]
        if isinstance(setting, int):
            sample = run([*base, "--gpu-mib", str(setting)], gpu)
            assert generated == sample["tokens"]
            row = dict(first_ms=sample["first_token_ms"], steps_ms=sample["step_ms"][1:len(generated)],
                       peak_rss_bytes=sample["memory_bytes"]["VmHWM"], peak_device_bytes=sample["nvml_sampled_peak_bytes"],
                       device=sample["device"], tokens=sample["tokens"])
        else:
            with tempfile.TemporaryDirectory(dir=a.scratch) as temp:
                path = Path(temp)/"rows.f32"
                cmd = [a.native, a.native_bin, body, ",".join(map(str, trace)), str(len(prompt)), "6", "99", "1", "f32", path]
                os.environ["DR_LLAMA_HOST_EXPERTS"] = setting
                os.environ["DR_LLAMA_LAST_ONLY"] = "1"
                sample = run(cmd, gpu)
                choices = sample["rounds"][0]
                row = dict(first_ms=sample["open_ms"]+choices[0]["ms"], steps_ms=[s["ms"] for s in choices[1:]],
                           peak_rss_bytes=sample["peak_rss_bytes"], peak_device_bytes=sample["nvml_sampled_peak_bytes"],
                           tokens=[s["argmax"] for s in choices])
        row["top1_agreement"] = sum(x == y for x,y in zip(generated, row["tokens"])) / len(generated)
        row["loadavg"] = os.getloadavg()
        records[mode].append(row)
    for mode in [*settings, *reversed(settings)]:
        record(mode)
    summary = {}
    for mode, rows in records.items():
        elapsed = [sum(r["steps_ms"]) for r in rows]
        summary[mode] = dict(first_ms=median(r["first_ms"] for r in rows),
                             decode_ms_per_token=median(elapsed)/(len(generated)-1),
                             following_tokens_per_second=1000*(len(generated)-1)/median(elapsed),
                             peak_device_bytes=median(r["peak_device_bytes"] for r in rows),
                             peak_rss_bytes=median(r["peak_rss_bytes"] for r in rows),
                             top1_agreement=median(r["top1_agreement"] for r in rows))
    a.out.write_text(json.dumps(dict(prompt=a.prompt, prompt_ids=prompt, generated=generated, text=first["text"],
                                    external_threads=6, kv="f32", settings=settings, summary=summary, trials=records), indent=2)+"\n")


if __name__ == "__main__":
    main()
