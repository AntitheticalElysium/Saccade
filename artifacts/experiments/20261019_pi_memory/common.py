"""Isolated, source-bound history-training study; original campaigns read only."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'artifacts/eda/pi_memory_v1'
BASE=ROOT/'artifacts/eda/oracle_v1';DIAG=ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1';OLD=ROOT/'artifacts/eda/pi_failure_localization_v1'
POOL=ROOT/'artifacts/eda/levers_mamba_long_pools_v1/raw';LEDGER=ROOT/'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'
BRIDGE=ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt'
PARENTS={s:BASE/f'transport/pi_seed{s}/pi_u3000.pt' for s in (1,2)}
for d in ('20260921_readout_ladder','20260927_levers','20261012_oracle','20261015_whiteboard'):sys.path.insert(0,str(ROOT/'artifacts/experiments'/d))
sys.path.insert(0,str(ROOT))
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(z,tmp);os.replace(tmp,p)
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pins(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in paths}
def digest(w):
    h=hashlib.sha256()
    for k,v in sorted(w.state_dict().items()):
        v=v.detach().cpu().contiguous();h.update(k.encode());h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def boot(x):
    a=torch.as_tensor(x).double().numpy();a=a[np.isfinite(a)];g=np.random.default_rng(2026101901)
    ix=g.integers(len(a),size=(4000,len(a)));b=a[ix].mean(-1);q=np.quantile(b,[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),low=float(q[0]),high=float(q[1]))
