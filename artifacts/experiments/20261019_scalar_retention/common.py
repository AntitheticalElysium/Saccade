"""Independent fixed scalar-retention study; original campaigns are read only."""
import os, sys, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'artifacts/eda/scalar_retention_v1'
PARENTS={s:ROOT/f'artifacts/eda/oracle_v1/transport/pi_seed{s}/pi_u3000.pt' for s in (1,2)}
RAW=ROOT/'artifacts/lewm_m4_canonical/raw/joint/step-010000.pt'
PARTNER=(torch.arange(81)+10)%81
SEED=2026101920
for d in ('20260921_readout_ladder','20260927_levers','20261012_oracle','20261015_whiteboard'):
    sys.path.insert(0,str(ROOT/'artifacts/experiments'/d))
sys.path.insert(0,str(ROOT))
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(z,tmp);os.replace(tmp,p)
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(8<<20),b''):h.update(a)
    return h.hexdigest()
def pins(paths):return {str(Path(p).resolve().relative_to(ROOT)):sha(p) for p in paths}
def episode_number(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def log(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
def settings():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
    torch.set_float32_matmul_precision('highest')
def world(seed):
    import pi_model
    m=pi_model.PIWorld();m.load_state_dict(load(PARENTS[seed])['world'],strict=True)
    for n,p in m.named_parameters():p.requires_grad_(n in ('space','time') or n.startswith(('embed.','action.','layers.','norm.')))
    assert not any(isinstance(x,nn.modules.batchnorm._BatchNorm) for x in m.modules())
    return m
def belief(m,context,past,action,repeat=False):
    if repeat:context=context[:,-1:].expand(-1,15,-1,-1);past=torch.zeros_like(past)
    z=torch.cat((context,torch.zeros_like(context[:,:1])),1)
    a=torch.cat((past,action[:,None],torch.zeros_like(action[:,None])),1)
    b,h=m.backbone_full(z,a)
    return b[:,14],h[:,14]
def head_inputs(b,h,tail):
    oh=F.one_hot(tail,17).flatten(1).to(b.dtype)
    return torch.cat((b,b[:,PARTNER.to(b.device)],h[:,None].expand(-1,81,-1),oh[:,None].expand(-1,81,-1)),-1)
class FutureHead(nn.Module):
    def __init__(self,d=819):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.Linear(256,240))
    def forward(self,x):return self.net(x).reshape(*x.shape[:-1],5,48).transpose(-3,-2)
def bootstrap_mean(a,seed=2026101928,n=4000):
    a=np.asarray(a,dtype=np.float64);assert a.ndim==1 and np.isfinite(a).all()
    rng=np.random.default_rng(seed);v=np.empty(n)
    for i in range(n):v[i]=a[rng.integers(len(a),size=len(a))].mean()
    return dict(n=len(a),mean=float(a.mean()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)))
