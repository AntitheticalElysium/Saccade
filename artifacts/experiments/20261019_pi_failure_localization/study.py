"""Paths and immutable-input helpers for two bounded localization diagnostics."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'artifacts/eda/pi_failure_localization_v1'
BASE=ROOT/'artifacts/eda/oracle_v1'
OUTCOME=ROOT/'artifacts/eda/pi_outcome_evaluation_v1'
MATCHED=ROOT/'artifacts/eda/world_candidate_assessment_v1'
DIAG=ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1'
POOL=ROOT/'artifacts/eda/levers_mamba_long_pools_v1/raw'
NAMES=('D_parent_ref','pi_s1','pi_s2')
CHECKPOINTS={'D_parent_ref':BASE/'paired_event/training/paired_u0000.pt',
             **{f'pi_s{s}':BASE/f'transport/pi_seed{s}/pi_u3000.pt'for s in (1,2)}}
COUNTERS=('health','food','drink','energy','wood','stone','coal','iron','diamond','sapling','wood_pickaxe','stone_pickaxe','iron_pickaxe','wood_sword','stone_sword','iron_sword')
HORIZONS=(1,4,8,16)
for subdir in ('20261012_oracle','20261015_whiteboard','20260927_levers'):
    sys.path.insert(0,str(ROOT/'artifacts/experiments'/subdir))
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    torch.save(z,tmp);os.replace(tmp,p)
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb')as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pins(paths):return {str(Path(p).relative_to(ROOT)):sha(p)for p in paths}
def digest(w):
    h=hashlib.sha256()
    for k,v in sorted(w.state_dict().items()):
        x=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(x.dtype).encode());h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def implementation():
    return [HERE/'PROTOCOL.md',HERE/'study.py',ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py',
      ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',ROOT/'artifacts/experiments/20261012_oracle/paired_model.py',
      ROOT/'artifacts/experiments/20261012_oracle/transport_model.py',ROOT/'artifacts/experiments/20261012_oracle/direct_model.py',
      ROOT/'artifacts/experiments/20260927_levers/tworld.py',ROOT/'d4mj/train.py',ROOT/'d4mj/mamba_recurrence.py',
      ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt']
def boot(x,mask=None):
    a=torch.as_tensor(x).double().numpy()
    if mask is not None:a=a[np.asarray(mask)]
    a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean=None,low=None,high=None)
    rng=np.random.default_rng(2026101901);ix=rng.integers(len(a),size=(4000,len(a)));b=a[ix].mean(1);q=np.quantile(b,[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),low=float(q[0]),high=float(q[1]))
