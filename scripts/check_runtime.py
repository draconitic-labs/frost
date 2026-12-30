"""Compare shipped CLI logits to independent fixtures and retained/evicted requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from time import perf_counter_ns
import numpy as np

def cli(exe,*args):
    return json.loads(subprocess.check_output([exe,*map(str,args)]))

class Server:
    def __init__(self, exe, *options):
        self.p=subprocess.Popen([exe,"serve",*options],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def call(self,op,**fields):
        start=perf_counter_ns()
        self.p.stdin.write(json.dumps(dict(op=op,**fields))+"\n")
        self.p.stdin.flush()
        r=json.loads(self.p.stdout.readline())
        if not r["ok"]: raise RuntimeError(r)
        return dict(**r["result"],server_ms=r["ms"],caller_ms=(perf_counter_ns()-start)/1e6)
    def close(self):
        self.p.stdin.close()
        if self.p.wait(): raise RuntimeError("server failed")

def check_logits(exe, qwen, smol, oracle, folder):
    result={}
    for label,path,tokens in [("qwen",qwen,np.fromfile(oracle/"tokens.u32","<u4")),("smol",smol,[504,3575,282])]:
        samples={}
        for backend in ["cpu","cuda"]:
            out=folder/f"{label}-{backend}.f32"
            info=cli(exe,"score",path,"--ids",",".join(map(str,tokens)),"--device",backend,"--logits",out)
            samples[backend]=np.fromfile(out,"<f4").reshape(len(tokens),-1)
            result[f"{label}_{backend}"]={**info,"logits_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}
        a,b=samples.values()
        np.testing.assert_array_equal(a.view("u4"),b.view("u4"))
        if label=="qwen":
            ref=np.fromfile(oracle/"logits.f32","<f4").reshape(a.shape)
            np.testing.assert_allclose(a,ref,rtol=0,atol=0.003)
            assert (a.argmax(axis=1)==ref.argmax(axis=1)).all()
            result["qwen_pytorch"]={"lanes":int(a.size),"max_abs":float(np.abs(a-ref).max()),"rms":float(np.sqrt(np.mean((a-ref)**2))),"top_ids":ref.argmax(axis=1).tolist(),"source_sha256":hashlib.sha256((oracle/"logits.f32").read_bytes()).hexdigest()}
    return result

def reject_nonfinite(call, model, checkpoint):
    """Update every enclosing checksum so a digest alone cannot reject the image."""
    image = checkpoint.read_bytes()
    assert image[:8] == b"DRREQ001"
    sections = []
    text = 72 + 4 * struct.unpack_from("<Q", image, 40)[0]
    if image[text:text+8] == b"DRQTEXT1":
        sizes = struct.unpack_from("<40Q", image, text + 16)
        # Section zero is a composite lexical prefix. Layers 2 and 3 are
        # the first standalone DeltaNet and sparse attention sections.
        start = text + 16 + len(sizes) * 8 + sizes[0]
        native = image[start:start+8] in (b"DRCDLT02", b"DRCDLT03")
        expected = ((b"DRCDLT01",), (b"DRCQSA01",))
        if native:
            expected = ((b"DRCDLT02", b"DRCDLT03"), (b"DRCQ8C01", b"DRCQ8H01"))
        for i, signatures in enumerate(expected, 1):
            assert image[start:start+8] in signatures
            end = start + sizes[i]
            reason = "nonfinite"
            if native and i == 1:
                count = struct.unpack_from("<I", image, start + 32)[0]
                if count or image[start:start+8] == b"DRCDLT03":
                    reason = "invalid native DeltaNet base, frames or records"
            sections.append(([(start, end), (text, len(image) - 32)], reason))
            start = end
        if native:
            # Also damage the very last pooled key, after 39 layers have restored.
            end = text + 16 + 8 * len(sizes) + sum(sizes[:-1])
            start = end - sizes[-2]
            assert image[start:start+8] in expected[1]
            sections.append(([(start, end), (text, len(image) - 32)], "nonfinite compact QSA index"))
    else:
        sections.append(([], "nonfinite"))  # Dense FP32 values live directly in the request.
    before = call("stats")
    path = checkpoint.with_suffix(".invalid")
    for nested, reason in sections:
        frames = nested + [(0, len(image))]
        data = bytearray(image)
        struct.pack_into("<f", data, frames[0][1] - 36, float("nan"))
        for start, end in frames:
            data[end-32:end] = hashlib.sha256(data[start:end-32]).digest()
        path.write_bytes(data)
        try:
            call("resume", model=model, request=model, path=str(path))
        except RuntimeError as error:
            assert reason in str(error), error
        else:
            raise AssertionError("accepted nonfinite checkpoint")
        after = call("stats")
        for key in ("models", "second_devices", "reserved_positions", "request_device_bytes", "pool"):
            assert after[key] == before[key], key
    return len(sections)


def switches(exe, qwen, smol, folder):
    policy=dict(top_k=50,temperature=2.,seed=42)
    s=Server(exe)
    call=s.call
    result={}
    try:
        for model,path in [("q",qwen),("s",smol)]: call("load",model=model,path=str(path),device="cuda")
        for model in ["q","s"]:
            gold=call("start",model=model,request=model,prompt="The capital of France is",**policy)
            result[model+"gold"]=[gold]+[call("advance",request=model) for _ in range(2)]
            call("close",request=model)
        for model in ["q","s"]:
            a=call("start",model=model,request=model,prompt="The capital of France is",**policy)
            assert a["token"]==result[model+"gold"][0]["token"]
        for model in ["q","s","q","s"]:
            index=1+len(result.get(model+"warm",[]))
            ready=call("ready",request=model); fresh=call("decide",request=model,fresh=True)
            step=call("advance",request=model)
            assert ready["token"]==fresh["token"]==result[model+"gold"][index-1]["token"]
            assert step["token"]==result[model+"gold"][index]["token"]
            result.setdefault(model+"warm",[]).append(dict(ready=ready,fresh=fresh,step=step))
        result["retained"]=call("stats")
        for model,path in [("q",qwen),("s",smol)]:
            call("close",request=model)
            call("start",model=model,request=model,prompt="The capital of France is",**policy)
            checkpoint=folder/(model+".state")
            parked=call("park",request=model,path=str(checkpoint))
            result[model+"rejected_nonfinite"]=reject_nonfinite(call,model,checkpoint)
            call("unload",model=model)
            evicted=call("stats")
            # Evict only our synced, private snapshot. The global weights page cache is shared.
            with checkpoint.open("rb") as f: os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            start=perf_counter_ns()
            load=call("load",model=model,path=str(path),device="cuda")
            resume=call("resume",model=model,request=model,path=str(checkpoint))
            ready=call("ready",request=model)
            return_ms=(perf_counter_ns()-start)/1e6
            fresh=call("decide",request=model,fresh=True)
            steps=[call("advance",request=model) for _ in range(2)]
            assert [ready["token"]]+[x["token"] for x in steps]==[x["token"] for x in result[model+"gold"]]
            assert fresh["token"]==ready["token"]==resume["token"]
            result[model+"evicted"]=dict(park=parked,after_unload=evicted,load=load,resume=resume,ready=ready,load_to_ready_ms=return_ms,fresh=fresh,steps=steps)
        return result
    finally: s.close()

def main():
    p=argparse.ArgumentParser()
    for name in ["exe","qwen","smol","oracle","scratch","out"]:p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.scratch) as folder:
        f=Path(folder)
        result=dict(logits=check_logits(a.exe,a.qwen,a.smol,a.oracle,f),switch=switches(a.exe,a.qwen,a.smol,f))
    a.out.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__": main()
