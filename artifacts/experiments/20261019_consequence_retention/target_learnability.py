"""Conventional learned future-query profile versus a no-history model."""
import argparse, json, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from study import HERE,SEEDS,STEPS,load,sha,write,state_sha

class QueryModel(nn.Module):
    def __init__(self,history=True):
        super().__init__();self.history=history
        self.frame=nn.Sequential(nn.Linear(12,32),nn.Tanh())
        self.attention=nn.Linear(32,1)
        self.query=nn.Linear(32,2)
    def forward(self,x):
        if not self.history:x=x[:,-1:]
        h=self.frame(2*x-1)
        return self.query((self.attention(h).softmax(1)*h).sum(1))

@torch.no_grad()
def predict(m,data,intervention=None):
    result=[]
    for first in range(0,len(data['x']),1024):
        x=data['x'][first:first+1024].copy()
        if intervention=='erase':x[:,0,:2]=0
        elif intervention=='visible':x[:,-1,:2]=x[:,0,:2]
        elif intervention=='swap':x[:,:,2:]=np.roll(data['x'][:,:,2:],1,axis=0)[first:first+len(x)]
        result.append(m(torch.tensor(x,dtype=torch.float32)).sigmoid().numpy())
    return np.concatenate(result)

def pins():
    files=[HERE/'target_learnability.py',HERE/'TARGET_LEARNABILITY.md',HERE/'study.py',HERE/'data_manifest.json']
    files+=list((HERE/'data').glob('*.npz'))
    return {str(f.relative_to(HERE)):sha(f) for f in files}

def train(history,seed):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    rng=np.random.default_rng(seed+10000);m=QueryModel(history)
    opt=torch.optim.Adam(m.parameters(),lr=.003);data=load('train');dev=load('dev')
    path=HERE/f'query_runs/{"history" if history else "last"}_seed{seed}'
    path.mkdir(parents=True,exist_ok=True);assert not (path/'identity.json').exists()
    identity=dict(seed=seed,history=history,initial_sha256=state_sha(m),pins=pins(),steps=STEPS,
                  parameters=sum(p.numel() for p in m.parameters()))
    write(path/'identity.json',identity)
    x=torch.tensor(data['x'],dtype=torch.float32);a=torch.tensor(data['action']);y=torch.tensor(data['outcome'])
    start=time.time()
    for step in range(STEPS):
        ix=torch.tensor(rng.integers(len(x),size=256));logits=m(x[ix])
        loss=F.binary_cross_entropy_with_logits(logits.gather(1,a[ix,None])[:,0],y[ix])
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (step+1)%500==0:
            q=predict(m,dev);t=dev['fork_counts']/64
            risk=float(-(t*np.log(q)+(1-t)*np.log1p(-q)).mean())
            row=dict(step=step+1,factual_loss=float(loss.detach()),dev_fork_risk=risk,elapsed=time.time()-start)
            with (path/'curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(history=history,seed=seed,**row)),flush=True)
    checkpoint=dict(model=m.state_dict(),optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),step=STEPS,identity=identity)
    torch.save(checkpoint,path/'step4000.pt')
    for k,v in identity['pins'].items():assert sha(HERE/k)==v,k
    write(path/'complete.json',dict(complete=True,checkpoint_sha256=sha(path/'step4000.pt'),
                 model_sha256=state_sha(m),elapsed=time.time()-start))

def restore(history,seed):
    path=HERE/f'query_runs/{"history" if history else "last"}_seed{seed}'
    complete=json.loads((path/'complete.json').read_text())
    assert sha(path/'step4000.pt')==complete['checkpoint_sha256']
    c=torch.load(path/'step4000.pt',map_location='cpu',weights_only=False)
    for k,v in c['identity']['pins'].items():assert sha(HERE/k)==v,k
    m=QueryModel(history);m.load_state_dict(c['model']);m.eval()
    assert state_sha(m)==complete['model_sha256'];return m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['history','last'],required=True)
    ap.add_argument('--seed',type=int,choices=SEEDS,required=True);a=ap.parse_args()
    train(a.kind=='history',a.seed)
