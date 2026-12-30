"""Publish a real artifact to a temporary library. Exercise both local entry points."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_runtime import Server

parser = argparse.ArgumentParser()
parser.add_argument("pack", type=Path)
parser.add_argument("--exe", type=Path, default=Path("target/release/draconitic"))
args = parser.parse_args()
with tempfile.TemporaryDirectory(dir=args.pack.parent) as root:
    os.environ["DRACONITIC_LIBRARY"] = root
    def call(*argv):
        return subprocess.check_output([args.exe, *argv], text=True).strip()

    obj = json.loads(call("--library", root, "publish", args.pack, "local"))
    assert json.loads(call("publish", args.pack, "local")) == obj
    assert json.loads(call("models")) == {"local": obj["sha256"]}
    path = Path(call("resolve", "local"))
    assert path.is_dir() and path.name == obj["sha256"]
    text = "The capital of France is"
    ids = json.loads(call("tokenize", "@local", text))
    assert ids == json.loads(call("tokenize", args.pack, text))
    server = Server(args.exe)
    try:
        server.call("load", model="m", path="@local", device="cpu")
        output = server.call("start", request="s", model="m", prompt=text)
        assert output["prompt_ids"] == ids
        server.call("close", request="s")
        server.call("unload", model="m")
    finally:
        server.close()
    with (path / "config.json").open("ab") as f:
        f.write(b" ")
    failure = subprocess.run([args.exe, "tokenize", "@local", text], capture_output=True, text=True)
    assert failure.returncode != 0 and "digest" in failure.stderr, failure.stderr
    print(json.dumps(dict(object=obj, tokens=ids, next_id=output["token"],
                          duplicate_reused=True, changed_object_rejected=True), indent=2))
