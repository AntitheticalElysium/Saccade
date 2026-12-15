"""Isolated head-only conditional-generation study paths and provenance."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'artifacts/eda/pi_stochastic_v1'
BASE=ROOT/'artifacts/eda/oracle_v1';ORI=ROOT/'artifacts/eda/pi_outcome_evaluation_v1';LOC=ROOT/'artifacts/eda/pi_failure_localization_v1'
POOL=ROOT/'artifacts/eda/levers_mamba_long_pools_v1/raw';MEM=ROOT/'artifacts/eda/pi_memory_v1'
PARENTS={s:BASE/f'transport/pi_seed{s}/pi_u3000.pt' for s in (1,2)}
for sub in ('20260921_readout_ladder','20260927_levers','20261012_oracle','20261015_whiteboard'):sys.path.insert(0,str(ROOT/'artifacts/experiments'/sub))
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
def settings():
    import direct_train as BT
    return BT.settings()
def world(seed):
    import pi_model as PI
    w=PI.PIWorld(init_seed={1:7,2:17}[seed]);w.load_state_dict(load(PARENTS[seed])['world']);w=w.cuda().eval()
    for p in w.parameters():p.requires_grad_(False)
    return w
def identities():
    import pi_model,paired_model,transport_model,direct_model,tworld,spatial,d4mj.mamba_recurrence
    return [HERE/'PROTOCOL.md',HERE/'SOLVER_AMENDMENT.md',HERE/'common.py',HERE/'model.py',*[Path(x.__file__) for x in (pi_model,paired_model,transport_model,direct_model,tworld,spatial,d4mj.mamba_recurrence)]]
