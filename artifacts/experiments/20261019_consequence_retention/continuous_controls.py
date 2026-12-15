"""Matched objective diagnostics at verified continuous encoder capacity."""
import argparse,json,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from study import HERE,SEEDS,STEPS,load,sha,write,state_sha
from target_learnability import QueryModel,restore as restore_query,predict

ARMS=('predictive','sum','constrained')
class Model(QueryModel):
    def __init__(self):
        super().__init__(True);self.observation=nn.Linear(32,12)
    def encode(self,x):
        h=self.frame(2*x-1);return (self.attention(h).softmax(1)*h).sum(1)

def pins():
    files=[HERE/'continuous_controls.py',HERE/'CONTINUOUS_CONTROLS.md',HERE/'target_learnability.py',
           HERE/'study.py',HERE/'data_manifest.json',HERE/'continuous_calibration.json']
    files+=list((HERE/'data').glob('*.npz'))
    return {str(f.relative_to(HERE)):sha(f) for f in files}

def calibrate():
    torch.set_num_threads(2);data=load('cal');rows=[]
    for seed in SEEDS:
        q=predict(restore_query(True,seed),data).astype(float);t=data['fork_counts']/64
        rows.append((-(t*np.log(q)+(1-t)*np.log1p(-q))).mean(0))
    risks=np.array(rows)
    out=dict(reference_risks=risks.tolist(),threshold_by_action=(risks.mean(0)+.01).tolist(),
             margin_nats=.01,gate_pass=bool((risks<.36).all()),training_only=True,
             sources={f'query_runs/history_seed{s}/complete.json':sha(HERE/f'query_runs/history_seed{s}/complete.json') for s in SEEDS},
             cal_sha256=sha(HERE/'data/cal_observations.npz'))
    write(HERE/'continuous_calibration.json',out);print(json.dumps(out),flush=True)

def train(arm,seed):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    model=Model();opt=torch.optim.Adam(model.parameters(),lr=.003)
    rng=np.random.default_rng(seed+10000);data=load('train');dev=load('dev')
    cal=json.loads((HERE/'continuous_calibration.json').read_text());assert cal['gate_pass']
    threshold=np.array(cal['threshold_by_action']);lam=np.ones(2);ema=None
    path=HERE/f'continuous_runs/{arm}_seed{seed}';path.mkdir(parents=True,exist_ok=True)
    assert not (path/'identity.json').exists()
    identity=dict(arm=arm,seed=seed,pins=pins(),initial_sha256=state_sha(model),steps=STEPS,
                  parameters=sum(p.numel() for p in model.parameters()))
    write(path/'identity.json',identity)
    x=torch.tensor(data['x'],dtype=torch.float32);a=torch.tensor(data['action']);r=torch.tensor(data['outcome'])
    y=torch.tensor(data['next_observation'],dtype=torch.float32);started=time.time()
    for step in range(STEPS):
        ix=torch.tensor(rng.integers(len(x),size=256));h=model.encode(x[ix]);act=a[ix];target=r[ix]
        obs_head=F.binary_cross_entropy_with_logits(model.observation(h.detach()),y[ix],reduction='none').sum(1).mean()
        native_head=F.binary_cross_entropy_with_logits(model.query(h.detach()).gather(1,act[:,None])[:,0],target)
        obs=F.binary_cross_entropy_with_logits(F.linear(h,model.observation.weight.detach(),model.observation.bias.detach()),y[ix],reduction='none').sum(1).mean()
        native_logits=F.linear(h,model.query.weight.detach(),model.query.bias.detach()).gather(1,act[:,None])[:,0]
        per_row=F.binary_cross_entropy_with_logits(native_logits,target,reduction='none')
        risk=torch.stack([per_row[act==aa].mean() for aa in (0,1)])
        enc=obs if arm=='predictive' else obs+risk.mean() if arm=='sum' else obs+(risk*torch.tensor(lam)).mean()
        loss=enc+obs_head+native_head
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        v=risk.detach().numpy()
        if arm=='constrained':
            ema=v.copy() if ema is None else .99*ema+.01*v
            lam=np.clip(lam+.5*(ema-threshold),0,64)
        if (step+1)%500==0:
            q=predict(model,dev);t=dev['fork_counts']/64
            out=dict(step=step+1,observation_risk=float(obs.detach()),native_risk_by_action=v.tolist(),
                     dev_fork_risk=float(-(t*np.log(q)+(1-t)*np.log1p(-q)).mean()),multipliers=lam.tolist(),elapsed=time.time()-started)
            with (path/'curve.jsonl').open('a') as f:f.write(json.dumps(out)+'\n')
            print(json.dumps(dict(arm=arm,seed=seed,**out)),flush=True)
    ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),step=STEPS,identity=identity,multipliers=lam,risk_ema=ema)
    torch.save(ck,path/'step4000.pt')
    for k,v in identity['pins'].items():assert sha(HERE/k)==v,k
    write(path/'complete.json',dict(complete=True,checkpoint_sha256=sha(path/'step4000.pt'),model_sha256=state_sha(model),
          multipliers=lam.tolist(),elapsed=time.time()-started))

def restore(arm,seed):
    path=HERE/f'continuous_runs/{arm}_seed{seed}';c=json.loads((path/'complete.json').read_text())
    assert sha(path/'step4000.pt')==c['checkpoint_sha256']
    ck=torch.load(path/'step4000.pt',map_location='cpu',weights_only=False)
    for k,v in ck['identity']['pins'].items():assert sha(HERE/k)==v,k
    m=Model();m.load_state_dict(ck['model']);m.eval();assert state_sha(m)==c['model_sha256'];return m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['calibrate','train'])
    ap.add_argument('--arm',choices=ARMS);ap.add_argument('--seed',type=int,choices=SEEDS);a=ap.parse_args()
    calibrate() if a.mode=='calibrate' else train(a.arm,a.seed)
