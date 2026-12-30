"""Score identical token IDs with the native engine and evaluate candidate distributions.
A JSON cases file maps names to extra score arguments (including --strata and --tensor-depth).
External rows may be supplied with --external NAME=FILE; use the same tokens and vocabulary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def compare(reference,candidate,ids):
    ref=np.memmap(reference,"<f4",mode="r").reshape(len(ids),-1)
    c=np.memmap(candidate,"<f4",mode="r").reshape(ref.shape)
    if not np.isfinite(ref).all() or not np.isfinite(c).all(): raise ValueError("nonfinite logits")
    kl=0.;square=0.;error=0.;same=0;diff=0;nll=0.
    for i,(x,y) in enumerate(zip(ref,c)):
        dx=x.astype(np.float64);dy=y.astype(np.float64)
        delta=dx-dy
        square+=delta@delta;error=max(error,float(abs(delta).max()))
        diff+=np.count_nonzero(x.view("u4")!=y.view("u4"))
        if i==len(ids)-1:continue
        dx-=dx.max();dy-=dy.max()
        px=np.exp(dx);log_z=np.log(px.sum());log_w=np.log(np.exp(dy).sum())
        kl+=(px/px.sum())@(dx-log_z-dy+log_w)
        nll+=log_w-dy[ids[i+1]];same+=int(x.argmax()==y.argmax())
    n=len(ids)-1
    return dict(lanes=int(ref.size),different_f32_bits=int(diff),max_abs=error,rms=float((square/ref.size)**.5),
                mean_kl=float(kl/n),top1_agreement=same/n,perplexity=float(np.exp(nll/n)),sha256=digest(candidate))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["exe","model","tokens","cases","scratch","out"]:p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--external",action="append",default=[])
    p.add_argument("--equal",action="append",default=[],metavar="CASE=CASE",help="require two complete score files to match bit for bit")
    a=p.parse_args()
    cases={name:[os.path.expandvars(value) for value in argv] for name,argv in json.loads(a.cases.read_text()).items()}
    if "reference" not in cases:raise ValueError("cases must include reference")
    ids=np.fromfile(a.tokens,"<u4").tolist()
    if len(ids)<2:raise ValueError("need at least two fixed tokens")
    with tempfile.TemporaryDirectory(dir=a.scratch) as temp:
        files={};reports={}
        for i,(name,extra) in enumerate(cases.items()):
            path=Path(temp)/f"{i}.f32"
            cmd=[str(a.exe),"score",str(a.model),"--batch-size","1","--token-file",str(a.tokens),"--logits",str(path),*extra]
            reports[name]=json.loads(subprocess.check_output(cmd))
            assert reports[name]["tokens"]==ids
            files[name]=path
        for x in a.external:
            name,src=x.split("=",1);files[name]=Path(src)
        comparisons={name:compare(files["reference"],f,ids) for name,f in files.items()}
        for equality in a.equal:
            left,right=equality.split("=",1)
            if comparisons[left]["sha256"]!=comparisons[right]["sha256"]:
                raise ValueError(f"different score bits for {left} and {right}")
        a.out.write_text(json.dumps(dict(tokens=ids,tokens_sha256=digest(a.tokens),cases=cases,
                quality=comparisons,runs={k:{f:v for f,v in run.items() if f not in ("positions","tokens")} for k,run in reports.items()}),indent=2)+"\n")
if __name__=="__main__":main()
