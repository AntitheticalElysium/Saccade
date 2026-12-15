"""Paths and exact fixed readers; no controller and no learning."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/world_candidate_assessment_v1'
BASE=ROOT/'artifacts/eda/oracle_v1'
for name in ('20260927_levers','20261012_oracle','20261015_whiteboard'):
    sys.path.insert(0,str(ROOT/'artifacts/experiments'/name))
CORE=('D_parent_ref','ic_s1','ic_s2','pi_s1','pi_s2')
ALL=CORE+('pi_enter_s1','pi_enter_s2')
CHECKPOINTS={'D_parent_ref':BASE/'paired_event/training/paired_u0000.pt',
    **{f'{kind}_s{s}':BASE/f'transport/{kind}_seed{s}/{kind}_u3000.pt' for kind in ('ic','pi') for s in (1,2)}}
for s in (1,2):CHECKPOINTS[f'pi_enter_s{s}']=CHECKPOINTS[f'pi_s{s}']
CELLS=[i for i in range(63) if i!=31]
ADJ=[22,30,32,40]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def load(path):return torch.load(path,map_location='cpu',weights_only=False,mmap=True)

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(data,temp);temp.replace(path)

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)

def pins(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in paths}

def reader_inputs():return [BASE/'snap_bank_readers.pt',BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt']

class Readers:
    def __init__(self):
        self.bank=load(reader_inputs()[0]);self.real=load(reader_inputs()[1])['heads']['real']

    @staticmethod
    def linear(x,head,bank=False):
        z=((x.float()-head['mu'])/head['sd']).double();w=head['w'].double()
        if bank:
            return (torch.cat([z,torch.ones(*z.shape[:-1],1,dtype=torch.float64)],-1)@w).float()
        return z@w[:-1]+w[-1]

    @torch.inference_mode()
    def decode(self,tokens):
        assert tokens.device.type=='cpu' and tokens.shape[-2:]==(81,192)
        local=tokens[...,CELLS,:];mob={}
        for name,head,threshold in (('real',self.real,self.real['thresholds']['dev_f1']),
            ('bank',self.bank['heads']['mob'],self.bank['thresholds'])):
            x=self.linear(local,head,name=='bank');flags=x>torch.as_tensor(threshold,dtype=x.dtype)
            z=torch.zeros(*tokens.shape[:-2],63,3,dtype=torch.bool)
            z[...,CELLS,:]=flags[...,[0,2,1]];mob[name]=z
        hud=self.linear(tokens[...,63:81,:].flatten(-2),self.bank['heads']['hud'],True)[...,:4]
        return dict(mob=mob,hud=hud)

    def parity(self,tokens):
        import direct_coherence as C
        from decision_proxies import hud_health
        a=self.decode(tokens);b=C.decode(tokens.float(),self.bank,self.real)
        for name in a['mob']:assert torch.equal(a['mob'][name],b['mob'][name][...,:3]),name
        assert torch.equal(a['hud'][...,0],hud_health(tokens.float(),self.bank['heads']['hud']))
        return dict(mob_real_equal=True,mob_bank_equal=True,health_equal=True)

def targets():
    p=load(BASE/'panel.pt');v=load(BASE/'snap_visible.pt')
    assert p['roots']==v['roots'];assert v['checks']['mob_mismatch_count']==0
    ids=[r['episode_id'] for r in p['roots']];assert len(ids)==len(set(ids))==200
    vv=v['visible'];m=vv[...,1071:1512].reshape(200,32,63,7)
    exact=torch.stack([m[...,0],m[...,1],m[...,2],m[...,3:].sum(-1)],-1)>0
    assert torch.equal(exact,p['layouts'].bool())
    truth=dict(roots=p['roots'],mob=p['layouts'][:,15:32,:,:3].bool(),
        hud=vv[:,15:32,1512:1516].float()*9,sleep=vv[:,15:32,1520].bool(),
        light=vv[:,15:32,1521].float(),actions=p['actions'][:,15:31],
        bright=torch.tensor([i in set(json.loads((BASE/'direct_generator/data/existing_eval_selection.json').read_text())['selected_indices']) for i in range(200)]),
        simulator_checks=v['checks'])
    for x in truth['mob'].unbind(0):x[:,31]=False
    return p,truth

def ci(x,mask=None):
    x=torch.as_tensor(x).double().numpy()
    if mask is not None:x=x[np.asarray(mask)]
    x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,mean=None,low=None,high=None)
    g=np.random.default_rng(2026101804);ix=g.integers(len(x),size=(4000,len(x)));b=x[ix].mean(1)
    return dict(n=len(x),mean=float(x.mean()),low=float(np.quantile(b,.025)),high=float(np.quantile(b,.975)))

def energy(x,y):
    """x [R,M,D], y [R,D]; unbiased ensemble energy score / sqrt(D)."""
    x=x.double();y=y.double();m=x.shape[1]
    attraction=(x-y[:,None]).norm(dim=-1).mean(1)
    spread=(torch.cdist(x,x).sum((1,2))/(m*(m-1))) if m>1 else torch.zeros_like(attraction)
    return (attraction-.5*spread)/np.sqrt(x.shape[-1])

