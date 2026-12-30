"""Alternate process order on one fixed Qwen4 trace; time the caller and sample each process's VRAM."""
import argparse,hashlib,json,os,statistics,subprocess,tempfile,threading,time
import numpy as np
from pathlib import Path
from bench_strata import Gpu
from check_runtime import Server

ids=[760,6511,314,9338,369,11751,13,561,6511]
expected=[11751,13,561,6511,314]
def main():
    p=argparse.ArgumentParser()
    for name in ["exe","native","native-bin","model","scratch","out"]:p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rounds",type=int,default=5);p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--host-experts",default=r"blk\.([0-9]|1[0-9]|20)\.ffn_.*_exps\.weight$")
    p.add_argument("--gpu-mib",type=int,default=6144)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--kv",choices=["f32","default"],default="f32")
    a=p.parse_args();gpu=Gpu()
    native_scores = None
    def watch(proc,peak,stop):
        while not stop.is_set():
            peak[0]=max(peak[0],gpu.used(proc.pid));stop.wait(.01)
    def collect(mode):
        nonlocal native_scores
        start=time.perf_counter_ns();peak=[0];stop=threading.Event();meta={};logs=[]
        if mode=="draconitic":
            server=Server(a.exe);proc=server.p
        else:
            env=dict(os.environ,DR_LLAMA_HOST_EXPERTS=a.host_experts,DR_LLAMA_LAST_ONLY="1")
            # A private file holds the comparator's logits for the equivalent one-row-per-step output.
            temp=tempfile.TemporaryDirectory(dir=a.scratch)
            cmd=[str(a.native),str(a.native_bin),str(a.model),",".join(map(str,ids)),"5",str(a.threads),"99",str(a.rounds),a.kv,str(Path(temp.name)/"scores.f32")]
            log=(Path(temp.name)/"stderr").open("w")
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
        thread=threading.Thread(target=watch,args=(proc,peak,stop));thread.start()
        try:
            if mode=="draconitic":
                load=server.call("load",model="q",path=str(a.model),device="cuda",gpu_mib=a.gpu_mib)
                meta["open_ms"]=(time.perf_counter_ns()-start)/1e6
                for i in range(a.rounds):
                    row=[server.call("start",model="q",request="r",ids=ids[:5])]
                    row.extend(server.call("advance",request="r") for _ in range(4))
                    assert [v["token"] for v in row]==expected
                    logs.append([v["caller_ms"] for v in row])
                    if i==a.rounds-1:meta["stats"]=server.call("stats")
                    server.call("close",request="r")
            else:
                out=proc.communicate()[0]
                if proc.returncode:raise RuntimeError((Path(temp.name)/"stderr").read_text()[-1500:])
                data=json.loads(out);meta["open_ms"]=data["open_ms"];meta["peak_rss_bytes"]=data["peak_rss_bytes"]
                native_rows = np.fromfile(Path(temp.name)/"scores.f32", "<f4").reshape(len(expected), data["vocab"])
                if native_scores is None:
                    native_scores = native_rows
                elif not np.array_equal(native_scores.view("u4"), native_rows.view("u4")):
                    raise ValueError("llama.cpp score bits changed across identical runs")
                for row in data["rounds"]:
                    assert [v["argmax"] for v in row]==expected
                    logs.append([v["ms"] for v in row])
        finally:
            stop.set();thread.join()
            if mode=="draconitic":server.close()
            else:log.close();temp.cleanup()
        return dict(backend=mode,loadavg=os.getloadavg(),peak_device_bytes=peak[0],rounds=logs,**meta)
    trials=[]
    for i in range(a.pairs):
        for mode in (("draconitic","llama.cpp") if i%2==0 else ("llama.cpp","draconitic")):
            trials.append(collect(mode))
    med=statistics.median
    summary={}
    for label in ["draconitic","llama.cpp"]:
        t=[r for r in trials if r["backend"]==label]
        summary[label]=dict(first_token_ms=med(r["open_ms"]+r["rounds"][0][0] for r in t),warm_prefill_ms=med(row[0] for r in t for row in r["rounds"][2:]),
            warm_decode_ms=med(x for r in t for row in r["rounds"][2:] for x in row[1:]),peak_device_bytes=med(r["peak_device_bytes"] for r in t))
    # Score after all timed runs to keep the independent distribution check outside the measurements.
    with tempfile.TemporaryDirectory(dir=a.scratch) as directory:
        target = Path(directory)/"rows.f32"
        command = [str(a.exe), "score", str(a.model), "--device", "cuda", "--gpu-mib", str(a.gpu_mib),
                   "--ids", ",".join(map(str, ids)), "--logits", str(target)]
        scored = json.loads(subprocess.check_output(command))
        rows = np.fromfile(target, "<f4").reshape(len(ids), scored["vocabulary"])[4:]
    np.testing.assert_array_equal(rows.argmax(axis=1), expected)
    np.testing.assert_array_equal(native_scores.argmax(axis=1), expected)
    delta = rows.astype(np.float64) - native_scores
    def log_prob(scores):
        shifted = scores.astype(np.float64) - scores.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    reference, native = log_prob(rows), log_prob(native_scores)
    comparison = dict(lanes=rows.size, max_abs=float(np.abs(delta).max()), rms=float(np.sqrt((delta**2).mean())),
                      mean_kl=float((np.exp(reference)*(reference-native)).sum(axis=1).mean()),
                      engine_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                      native_sha256=hashlib.sha256(native_scores.tobytes()).hexdigest())
    a.out.write_text(json.dumps(dict(tokens=ids,generated=expected,host_experts=a.host_experts,
                                    gpu_mib=a.gpu_mib,host_threads=a.threads,kv=a.kv,comparison=comparison,
                                    summary=summary,trials=trials),indent=2)+"\n")
if __name__=="__main__":main()
