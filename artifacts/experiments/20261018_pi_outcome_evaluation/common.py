"""Fixed plain-PI outcome assay: paths, hashes, labels and reader family."""
from pathlib import Path
import copy,hashlib,json,sys
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/pi_outcome_evaluation_v1'
POOL=ROOT/'artifacts/eda/levers_mamba_long_pools_v1/raw'
LEDGER=ROOT/'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'
OLD=ROOT/'artifacts/eda/candidate_evaluation_v1'
for name in ('20260921_readout_ladder','20260927_levers','20261012_oracle','20261015_whiteboard'):
    sys.path.insert(0,str(ROOT/'artifacts/experiments'/name))
NAMES=('D_parent_ref','pi_s1','pi_s2')
READER_SEEDS=(191,192)
ROUTES=('post','belief','root')
CHECKPOINTS={'D_parent_ref':ROOT/'artifacts/eda/oracle_v1/paired_event/training/paired_u0000.pt',
 **{f'pi_s{s}':ROOT/f'artifacts/eda/oracle_v1/transport/pi_seed{s}/pi_u3000.pt' for s in (1,2)}}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def pins(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in paths}
def load(path):return torch.load(path,map_location='cpu',weights_only=False,mmap=True)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def digest(w):
    h=hashlib.sha256()
    for k,v in sorted(w.state_dict().items()):
        x=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(x.dtype).encode());h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class OutcomeReader(nn.Module):
    """Existing native readout and model head, with only reward lead0 used."""
    def __init__(self,config,readout_state):
        super().__init__()
        from d4mj.agent import Heads
        self.readout=nn.Sequential(nn.Linear(448,256),nn.LayerNorm(256),nn.GELU())
        self.readout.load_state_dict(readout_state)
        canonical=Heads(config)
        self.body=canonical.model_body;self.reward=canonical.reward;self.continuation=canonical.continuation
        self.register_buffer('centers',canonical.centers.detach().clone());self.leads=config.mtp_leads;self.bins=config.bins
    def forward(self,state,history):
        x=torch.cat([state,history],-1).float();x=self.readout(x).mean(-2);x=self.body(x)
        return self.reward(x).view(-1,self.leads,self.bins)[:,0].float(),self.continuation(x)[:,0].float()

def action_history(actions):
    x=torch.zeros(len(actions),81,256,device=actions.device)
    x[:,:,:17]=torch.nn.functional.one_hot(actions.long(),17).float()[:,None]
    return x

def decode_reward(logits,centers):
    x=(logits.softmax(-1)*centers).sum(-1)
    return x.sign()*torch.expm1(x.abs())

def implementation_inputs():
    return [HERE/'PROTOCOL.md',HERE/'common.py',ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py',
      ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',ROOT/'artifacts/experiments/20261012_oracle/paired_model.py',
      ROOT/'artifacts/experiments/20261012_oracle/transport_model.py',ROOT/'artifacts/experiments/20261012_oracle/direct_model.py',
      ROOT/'artifacts/experiments/20260927_levers/tworld.py',ROOT/'artifacts/experiments/20260921_readout_ladder/spatial.py',
      ROOT/'d4mj/train.py',ROOT/'d4mj/agent.py',ROOT/'d4mj/mamba_recurrence.py',
      ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt']
