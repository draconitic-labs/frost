"""Within-model paired dispatch timing and exact warm/evicted comparisons through JSONL."""
import argparse
import json
from pathlib import Path
import statistics
from check_runtime import Server

p=argparse.ArgumentParser()
for name in ["exe","model","out"]:p.add_argument("--"+name,type=Path,required=True)
p.add_argument("--gpu-mib",type=int,default=6144)
args=p.parse_args()
s=Server(args.exe)
try:
    s.call("load",model="q",path=str(args.model),device="cuda",gpu_mib=args.gpu_mib)
    series=[]
    for i,grouped in enumerate([False,True,True,False,False,True,True,False,False,True]):
        s.call("batch_experts",model="q",enabled=grouped)
        a=s.call("start",model="q",request="a",prompt="The capital of France is")
        steps=[s.call("advance",request="a") for _ in range(4)]
        assert [x["token"] for x in [a]+steps]==[11751,13,561,6511,314]
        series.append(dict(grouped=grouped,warmup=i<2,prefill_ms=a["caller_ms"],following_ms=[v["caller_ms"] for v in steps],stats=s.call("stats")))
        s.call("close",request="a")
    report=dict(series=series)
    for grouped in [True,False]:
        rows=[r for r in series if r["grouped"]==grouped and not r["warmup"]]
        report[str(grouped)]=dict(prefill_ms=statistics.median(r["prefill_ms"] for r in rows),following_ms=statistics.median(t for r in rows for t in r["following_ms"]))
    args.out.write_text(json.dumps(report,indent=2)+"\n")
finally:s.close()
