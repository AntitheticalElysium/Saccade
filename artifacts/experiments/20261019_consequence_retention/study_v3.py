"""Registered learned two-state retention study; no project model imports."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, datetime, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
SEEDS=(11,29,47)
ARMS=('predictive','sum','constrained','outcome_reference')
STEPS=4000

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def state_sha(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def prepare():
    folder=HERE/'data';folder.mkdir(exist_ok=True)
    if (HERE/'data_manifest.json').exists():raise ValueError('immutable existing data')
    manifest={}
    for split,n,seed,T in [('train',65536,2026101951,16),('cal',16384,2026101952,16),
            ('dev',8192,2026101953,16),('test16',32768,2026101954,16),
            ('test32',32768,2026101955,32)]:
        rng=np.random.default_rng(seed)
        s=(rng.random(n)<.1).astype(np.uint8)
        nuisance=rng.integers(0,2,(n,2),dtype=np.uint8)
        obs=np.zeros((n,T+1,12),np.uint8)
        obs[:,0,0]=1;obs[:,0,1]=s;obs[:,:,2:4]=nuisance[:,None]
        obs[:,:,4:]=rng.integers(0,2,(n,T+1,8),dtype=np.uint8)
        a=rng.integers(0,2,n,dtype=np.int64)
        p=np.where(a==s,.9,.1)
        y=(rng.random(n)<p).astype(np.float32)
        public=dict(x=obs[:,:T],next_observation=obs[:,T],action=a,outcome=y)
        if split!='train':
            pp=np.where(np.arange(2)[None,:]==s[:,None],.9,.1)
            public['fork_counts']=rng.binomial(64,pp).astype(np.uint8)
        np.savez(folder/f'{split}_observations.npz',**public)
        np.savez(folder/f'{split}_audit.npz',s=s,nuisance=nuisance)
        manifest[split]=dict(episodes=n,seed=seed,delay=T,fork_draws=0 if split=='train' else 64,
            sha256={f.name:sha(f) for f in folder.glob(f'{split}_*')})
    write(HERE/'data_manifest.json',manifest)
    print(json.dumps({'prepared':list(manifest)}),flush=True)

def load(split):
    # Deliberately never opens *_audit.npz. Hidden labels are evaluation-only.
    data=np.load(HERE/f'data/{split}_observations.npz')
    return {k:data[k] for k in data.files}

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=nn.Sequential(nn.Linear(12,32),nn.Tanh())
        self.attention=nn.Linear(32,1)
        self.code=nn.Linear(32,2)
        self.observation=nn.Parameter(.1*torch.randn(2,12))
        self.outcome=nn.Parameter(.1*torch.randn(2,2))
        self.temperature=1.

    def forward(self,x):
        h=self.frame(2*x-1)
        weight=self.attention(h).softmax(1)
        logits=self.code((weight*h).sum(1))
        if self.training:
            return F.gumbel_softmax(logits,tau=self.temperature,hard=True,dim=-1)
        return logits.softmax(-1)

@torch.no_grad()
def scores(model,data,device,intervention=None):
    was_training=model.training;model.eval()
    rows=[]
    for start in range(0,len(data['x']),1024):
        x=data['x'][start:start+1024].copy()
        if intervention=='erase':x[:,0,1]=0;x[:,0,0]=0
        elif intervention=='visible':x[:,-1,0]=1;x[:,-1,1]=x[:,0,1]
        elif intervention=='swap':x[:,:,2:]=np.roll(data['x'][:,:,2:],1,axis=0)[start:start+len(x)]
        rows.append(model(torch.as_tensor(x,dtype=torch.float32,device=device)).cpu().numpy())
    b=np.concatenate(rows);o=model.outcome.detach().cpu().numpy();q=1/(1+np.exp(-o))
    obs=model.observation.detach().cpu().numpy();v=1/(1+np.exp(-obs))
    out={'state_probability':b,'outcome_by_state_action':q,'observation_by_state':v}
    if 'fork_counts' in data:
        y=data['fork_counts'].astype(np.float64)/64
        per_state=-(y[:,None,:]*np.log(q[None,:,:])+(1-y[:,None,:])*np.log1p(-q[None,:,:]))
        out['fork_risk_by_root_action']=(b[:,:,None]*per_state).sum(1)
        out['fork_risk_by_action']=out['fork_risk_by_root_action'].mean(0)
    model.train(was_training)
    return out

def pinset():
    files=[HERE/'study.py',HERE/'study_v3.py',HERE/'IMPLEMENTATION_AMENDMENT.md',HERE/'REPRESENTATION_ONLY_AMENDMENT.md',HERE/'PROTOCOL.md',HERE/'PROOF.md',HERE/'data_manifest.json']
    files+=list((HERE/'data').glob('*.npz'))
    return {str(f.relative_to(HERE)):sha(f) for f in files}

def verify_pins(expected):
    for name,digest in expected.items():assert sha(HERE/name)==digest,name

def train(arm,seed,device,resume=False):
    assert arm in ARMS and seed in SEEDS
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(seed);np.random.seed(seed)
    data=load('train');dev=load('dev');model=Model().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    rng=np.random.default_rng(seed+10000)
    initial=state_sha(model);pins=pinset()
    path=HERE/f'runs_v3/{arm}_seed{seed}';path.mkdir(parents=True,exist_ok=True)
    if (path/'complete.json').exists():raise ValueError('already complete')
    if (path/'identity.json').exists() and not resume:raise ValueError('existing run requires resume')
    thresholds=np.zeros(2)
    if arm=='constrained':
        reference=json.loads((HERE/'reference_calibration_v3.json').read_text())
        assert reference['gate_pass'];thresholds=np.array(reference['threshold_by_action'])
        pins['reference_calibration_v3.json']=sha(HERE/'reference_calibration_v3.json')
    lam=np.ones(2);ema=None;begin=0
    if resume:
        ck=torch.load(path/'latest.pt',map_location=device,weights_only=False)
        verify_pins(ck['pins']);assert ck['pins']==pins
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        rng.bit_generator.state=ck['numpy_rng'];torch.set_rng_state(ck['torch_rng'].cpu())
        if device.startswith('cuda'):torch.cuda.set_rng_state_all([v.cpu() for v in ck['cuda_rng']])
        lam=ck['multipliers'];ema=ck['risk_ema'];begin=ck['step']
    else:
        write(path/'identity.json',dict(arm=arm,seed=seed,initial_sha256=initial,source_data_sha256=pins,
              parameters=sum(p.numel() for p in model.parameters()),device=device,torch=torch.__version__,
              deployed_memory='learned history attention internally; sampled one-bit terminal representation; no probability vector passed to heads/policy',
              registered_steps=STEPS,thresholds=thresholds.tolist()))
    x=torch.tensor(data['x'],dtype=torch.float32,device=device)
    target=torch.tensor(data['next_observation'],dtype=torch.float32,device=device)
    action=torch.tensor(data['action'],dtype=torch.long,device=device)
    reward=torch.tensor(data['outcome'],dtype=torch.float32,device=device)
    started=time.time()
    for step in range(begin,STEPS):
        ix=torch.tensor(rng.integers(len(x),size=256),device=device)
        model.temperature=1-.8*step/(STEPS-1)
        p=model(x[ix]);t=target[ix];a=action[ix];r=reward[ix]
        # The decoders are fitted at matched scale in every arm.
        obs_head=F.binary_cross_entropy_with_logits(model.observation[None].expand(len(ix),-1,-1),
                 t[:,None].expand(-1,2,-1),reduction='none').sum(-1)
        rlogits=model.outcome[:,a].T
        out_head=F.binary_cross_entropy_with_logits(rlogits,r[:,None].expand(-1,2),reduction='none')
        head_loss=(p.detach()*(obs_head+out_head)).sum(1).mean()
        obs_encoder=(p*obs_head.detach()).sum(1).mean()
        row_out=(p*out_head.detach()).sum(1)
        per_action=torch.stack([row_out[a==act].mean() for act in (0,1)])
        if arm=='predictive':encoder_loss=obs_encoder
        elif arm=='sum':encoder_loss=obs_encoder+per_action.mean()
        elif arm=='outcome_reference':encoder_loss=per_action.mean()
        else:encoder_loss=obs_encoder+(per_action*torch.tensor(lam,device=device)).mean()
        loss=head_loss+encoder_loss
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        risk=per_action.detach().cpu().numpy()
        if arm=='constrained':
            ema=risk.copy() if ema is None else .99*ema+.01*risk
            lam=np.clip(lam+.5*(ema-thresholds),0,64)
        if (step+1)%250==0:
            d=scores(model,dev,device)
            row=dict(step=step+1,observation_sum=float(obs_encoder.detach()),outcome_by_action=risk.tolist(),
                     dev_fork_risk=d['fork_risk_by_action'].tolist(),multipliers=lam.tolist(),
                     gradient_norm=float(norm),elapsed=time.time()-started)
            with (path/'curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(arm=arm,seed=seed,**row)),flush=True)
        if (step+1)%1000==0:
            ck=dict(step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),
                 numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if device.startswith('cuda') else [],
                 multipliers=lam,risk_ema=ema,pins=pins,initial_sha256=initial)
            tmp=path/'latest.tmp';torch.save(ck,tmp);tmp.replace(path/'latest.pt')
            # Immutable registered stage snapshots retain optimizer and RNG.
            torch.save(ck,path/f'step{step+1}.pt')
    verify_pins(pins)
    write(path/'complete.json',dict(complete=True,step=STEPS,model_sha256=state_sha(model),
         checkpoint_sha256=sha(path/'latest.pt'),elapsed=time.time()-started,
         multipliers=lam.tolist(),initial_sha256=initial))

def restore(arm,seed,device='cpu'):
    path=HERE/f'runs_v3/{arm}_seed{seed}'
    complete=json.loads((path/'complete.json').read_text())
    assert sha(path/'latest.pt')==complete['checkpoint_sha256']
    ck=torch.load(path/'latest.pt',weights_only=False,map_location=device);verify_pins(ck['pins'])
    model=Model().to(device);model.load_state_dict(ck['model']);model.eval()
    assert state_sha(model)==complete['model_sha256']
    return model

def calibrate():
    torch.set_num_threads(2);data=load('cal');rows=[]
    for seed in SEEDS:
        model=restore('outcome_reference',seed)
        risk=scores(model,data,'cpu')['fork_risk_by_action']
        rows.append(dict(seed=seed,risk_by_action=risk.tolist()))
    risks=np.array([r['risk_by_action'] for r in rows])
    result=dict(gate_pass=bool((risks<.36).all()),references=rows,
         threshold_by_action=(risks.mean(0)+.01).tolist(),margin_nats=.01,
         training_only=True,source_sha256=sha(HERE/'study_v3.py'),data_sha256=sha(HERE/'data/cal_observations.npz'))
    write(HERE/'reference_calibration_v3.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','calibrate'])
    ap.add_argument('--arm',choices=ARMS);ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--device',default='cpu');ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='calibrate':calibrate()
    else:train(args.arm,args.seed,args.device,args.resume)
