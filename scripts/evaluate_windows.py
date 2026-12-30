"""Compare independent, reset WikiText-2 windows at identical token IDs and aggregate by prediction."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


def articles(path):
    title = None
    paragraphs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        heading = re.fullmatch(r"= ([^=]+) =", line)
        if heading:
            if title and paragraphs:
                yield title, "\n\n".join(paragraphs)
            title = heading[1]
            paragraphs = []
        elif line and not line.startswith("="):
            paragraphs.append(line)
    if title and paragraphs:
        yield title, "\n\n".join(paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "model", "strata", "wiki", "quant", "native", "native-bin", "scratch", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    # Select article positions before scoring. Limiting the source text avoids oversized argv.
    pool = [(name, text[:12000]) for name, text in articles(args.wiki) if len(text) >= 3000]
    if not 1 <= args.windows <= len(pool) or args.length < 2:
        parser.error("invalid number or length of test windows")
    selected = [pool[(2*i+1)*len(pool)//(2*args.windows)] for i in range(args.windows)]
    records = []
    for title, text in selected:
        ids = json.loads(subprocess.check_output([args.exe, "tokenize", args.model, text]))[:args.length]
        if len(ids) != args.length:
            raise ValueError(f"article {title} has too few tokens")
        with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
            directory = Path(temp)
            token_file = directory/"tokens.u32"
            np.asarray(ids, "<u4").tofile(token_file)
            native_scores = directory/"q6.f32"
            # Decode one position per call on each side; both reset for every window.
            with (directory/"llama.log").open("w") as log:
                native = subprocess.run([args.native, args.native_bin, args.quant, ",".join(map(str, ids)),
                                         "1", "6", "99", "1", "f32", native_scores], stderr=log,
                                        stdout=subprocess.PIPE, text=True)
            if native.returncode:
                raise RuntimeError((directory/"llama.log").read_text()[-1500:])
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", STRATA_FILE=str(args.strata))
            result = directory/"quality.json"
            scripts = Path(__file__).resolve().parent
            subprocess.run([sys.executable, scripts/"evaluate.py", "--exe", args.exe, "--model", args.model,
                            "--cases", scripts.parent/"fixtures/qwen3-cases.json", "--tokens", token_file,
                            "--scratch", directory, "--external", f"q6_k={native_scores}",
                            "--equal", "rdo6=rdo6_dense", "--out", result], check=True, env=env)
            report = json.loads(result.read_text())
            records.append(dict(article=title, tokens=ids, tokens_sha256=report["tokens_sha256"],
                                predictions=len(ids)-1, quality=report["quality"]))
    total = sum(r["predictions"] for r in records)
    summary = {}
    for case in records[0]["quality"]:
        def mean(key, transform=float):
            return sum(r["predictions"]*transform(r["quality"][case][key]) for r in records)/total
        summary[case] = dict(perplexity=math.exp(mean("perplexity", math.log)),
                             mean_kl=mean("mean_kl"), top1_agreement=mean("top1_agreement"),
                             scored_lanes=sum(r["quality"][case]["lanes"] for r in records))
    with args.wiki.open("rb") as source:
        corpus_hash = hashlib.file_digest(source, "sha256").hexdigest()
    args.out.write_text(json.dumps(dict(corpus=args.wiki.name, file_sha256=corpus_hash, eligible_articles=len(pool),
                                        predictions=total, quality=summary, windows=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
