"""Counterbalanced open-to-token trials with file-specific cache control and process VRAM sampling."""
import argparse
import ctypes as C
import json
import mmap
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import threading

class Process(C.Structure):
    _fields_=[("pid",C.c_uint),("used",C.c_ulonglong),("gpu_instance",C.c_uint),("compute_instance",C.c_uint)]
class Gpu:
    def __init__(self):
        self.lib=C.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2(): raise RuntimeError("NVML init")
        self.dev=C.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.dev)):raise RuntimeError("NVML device")
    def used(self,pid):
        count=C.c_uint(128)
        items=(Process*count.value)()
        if self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.dev,C.byref(count),items):return 0
        return next((item.used for item in items[:count.value] if item.pid==pid),0)

def cache(file,cold):
    with file.open("rb") as f:
        if cold: os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        else:
            while f.read(8<<20):pass
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as m:
            n=(len(m)+mmap.PAGESIZE-1)//mmap.PAGESIZE
            vec=(C.c_ubyte*n)()
            at=C.addressof(C.c_char.from_buffer(m))
            if C.CDLL(None,use_errno=True).mincore(C.c_void_p(at),C.c_size_t(len(m)),vec):raise OSError(C.get_errno())
            return sum(x&1 for x in vec)/n

def run(command,gpu):
    start=time.monotonic_ns()
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    peak=0
    done=threading.Event()
    def sample():
        nonlocal peak
        while not done.is_set():
            peak=max(peak,gpu.used(proc.pid))
            done.wait(.008)
    monitor=threading.Thread(target=sample)
    monitor.start()
    try:
        out,err=proc.communicate()
    finally:
        done.set()
        monitor.join()
    if proc.returncode:raise RuntimeError(err.decode())
    return dict(**json.loads(out),nvml_sampled_peak_bytes=peak,process_ms=(time.monotonic_ns()-start)/1e6)

def main():
    p=argparse.ArgumentParser()
    for key in ["exe","model","strata","scratch","out"]:p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--rounds",type=int,default=4)
    a=p.parse_args()
    # Create a dedicated file so cache eviction can only affect this experiment.
    own=a.scratch/"load-trial.strata"
    if not own.exists():
        with a.strata.open("rb") as src,own.open("xb") as dst:
            shutil.copyfileobj(src,dst,8<<20);dst.flush();os.fsync(dst.fileno())
    import hashlib
    def sha(path):
        with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    file_hash=sha(own)
    if file_hash!=sha(a.strata):raise ValueError("scratch copy differs")
    gpu=Gpu()
    base=[str(a.exe),"generate",str(a.model),"The capital of France is","-n","6","--json","--device","cuda","--strata",str(own),"--depth",str(a.depth)]
    policies=[("pipeline","dense"),("ordered","compact"),("barrier","compact"),("ordered","dense")]
    # Register file digest and prime the driver JIT and each execution path before the trials.
    for order,pack in policies:run(base+["--load-order",order,"--packing",pack],gpu)
    records=[];tokens=None
    for cold in (False,True):
        for round_id in range(a.rounds):
            for j in range(len(policies)):
                order,pack=policies[(j+round_id)%len(policies)]
                before=cache(own,cold)
                sample=run(base+["--load-order",order,"--packing",pack],gpu)
                if tokens is None:tokens=sample["tokens"]
                assert sample["tokens"]==tokens
                records.append(dict(cache="evicted" if cold else "warmed",resident_fraction_before=before,
                                    loadavg=os.getloadavg(),round=round_id,order=order,packing=pack,**sample))
    summary=[]
    for mode in ["warmed","evicted"]:
        for order,pack in policies:
            subset=[r for r in records if (r["cache"],r["order"],r["packing"])==(mode,order,pack)]
            med=lambda v:statistics.median(v)
            summary.append(dict(cache=mode,order=order,packing=pack,first_token_ms=med(r["first_token_ms"] for r in subset),
                following_ms=med(t for r in subset for t in r["step_ms"][1:]),
                peak_rss_bytes=med(r["memory_bytes"]["VmHWM"] for r in subset),
                peak_device_bytes=med(r["nvml_sampled_peak_bytes"] for r in subset),
                file_resident_fraction=med(r["resident_fraction_before"] for r in subset),
                first_projection_end_ms=med(r["strata"]["first_projection_end_ms"] for r in subset),
                last_matrix_ready_ms=med(r["strata"]["last_matrix_ready_ms"] for r in subset),
                wait_ms=med(r["strata"]["wait_ms"] for r in subset)))
    a.out.write_text(json.dumps(dict(tokens=tokens,file_sha256=file_hash,summary=summary,trials=records),indent=2)+"\n")
if __name__=="__main__":main()
