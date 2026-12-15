"""Small CPU-only helpers for the bounded, existing-checkpoint diagnosis."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'artifacts/eda/oracle_v1'
OLD=ROOT/'artifacts/eda/world_candidate_assessment_v1'
OUT=ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1'
NAMES=('D_parent_ref','pi_s1','pi_s2')
COUNTERS=('health','food','drink','energy','wood','stone','coal','iron','diamond','sapling','wood_pickaxe','stone_pickaxe','iron_pickaxe','wood_sword','stone_sword','iron_sword')
HORIZONS=(1,4,8,16)
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261012_oracle'))
sys.path.insert(0,str(ROOT/'artifacts/experiments/20260927_levers'))
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    torch.save(z,tmp);os.replace(tmp,p)
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pins(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in paths}
def summary(x,mask=None):
    a=torch.as_tensor(x).double().numpy()
    if mask is not None:a=a[np.asarray(mask)]
    a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean=None,low=None,high=None)
    g=np.random.default_rng(2026101807);ix=g.integers(len(a),size=(4000,len(a)))
    b=a[ix].mean(1);q=np.quantile(b,[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),low=float(q[0]),high=float(q[1]))
def energy(x,y):
    x=x.double();y=y.double();m=x.shape[1]
    cross=torch.linalg.vector_norm(x-y[:,None],dim=-1).mean(1)
    spread=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').sum((1,2))/(m*(m-1)) if m>1 else 0
    return (cross-.5*spread)/np.sqrt(x.shape[-1])
