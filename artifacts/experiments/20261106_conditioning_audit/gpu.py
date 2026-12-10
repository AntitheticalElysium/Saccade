"""Frozen inference only. See PLAN.md; physical loop mechanically checked against canonical sample()."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import copy, hashlib, importlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

R = importlib.import_module('artifacts.experiments.20261106_determinant_routes.routes')
M, TR, S, CV = R.M, R.TR, R.S, R.CV
HERE = Path(__file__).resolve().parent
K = 16

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def ladder(top, n=16):
    # Same device, dtype and arithmetic order as the canonical sample(), for the bitwise sham.
    i=torch.arange(n,device=CV.DEV,dtype=torch.float64)
    return ((top ** (1/7) + i/(n-1) * (.002 ** (1/7) - top ** (1/7))) ** 7).cpu().numpy()

def vector(p, v, kind):
    if kind in R.SLOT: return p[..., R.SLOT[kind], :]
    return torch.cat([p[..., :63, :].flatten(-2), v], -1)

def metric(p, v, kind, reader):
    if kind in R.SLOT: return reader(torch.cat([p[..., R.SLOT[kind], :], v], -1))['y'].softmax(-1)
    return reader(torch.cat([p[..., CV.PLAYER, :], v, p[..., :63, :].mean(-2)], -1))['y'].softmax(-1)

@torch.no_grad()
def physical(den, shapes, action, mem, fix, cache, cfg, seed, kind, reader, A, B, recipe, record=True):
    dev, s = mem.device, cfg['edm']['sampler']
    n = 16
    gamma = min(s['s_churn']/n, math.sqrt(2)-1)
    if recipe == 'base5': sig = ladder(5).tolist(); prefix = 0
    elif recipe == 'max20': sig = ladder(20).tolist(); prefix = 0
    elif recipe == 'prefix20':
        pref = (20 ** (1/7) + np.arange(5)/4 * (5 ** (1/7)-20 ** (1/7))) ** 7
        sig = pref[:-1].tolist() + ladder(5).tolist(); prefix = 4
    else: raise ValueError(recipe)
    sig += [0.]
    gen = torch.Generator(device=dev).manual_seed(seed)
    randn = lambda shape: torch.randn(shape, device=dev, generator=gen)
    batch = mem.shape[0]
    zp, zv = randn((batch,1,*shapes[0])), randn((batch,1,*shapes[2]))
    p, v = sig[0]*zp, sig[0]*zv
    g0 = torch.zeros((batch,1,*shapes[1]), device=dev)
    delta = B-A
    proj = lambda pp,vv: ((vector(pp,vv,kind)-A) * delta).sum(-1) / delta.square().sum()
    eps_proj = (vector(zp,zv,kind) * delta).sum(-1) / delta.norm()
    out = {'sigma': [], 'estimate_projection': [], 'state_probability': [], 'estimate_probability': []}
    first_input = None
    for i,(sn,snext) in enumerate(zip(sig[:-1],sig[1:])):
        ga = gamma if i >= prefix and s['s_tmin'] <= sn <= s['s_tmax'] else 0.
        hat = sn*(1+ga)
        if ga:
            p, v = (x + math.sqrt(hat**2-sn**2)*s['s_noise']*randn(x.shape) for x in (p,v))
        if i == 0: first_input = (p.clone(),v.clone(), hat)
        with TR.autocast(dev,cfg):
            D,_ = M.denoised(den,(p,g0,v),torch.full((batch,1),hat,device=dev),action,mem,fix,cache,
                             cfg['perception']['periphery']['tanh_clamp'],cfg['edm']['sigma_data'])
        p, v = (x+(snext-hat)*(x-d)/hat for x,d in ((p,D[0]),(v,D[2])))
        if record:
            out['sigma'].append(hat)
            out['estimate_projection'].append(proj(D[0],D[2]).cpu())
            out['state_probability'].append(metric(p[:,0],v[:,0],kind,reader).cpu())
            out['estimate_probability'].append(metric(D[0][:,0],D[2][:,0],kind,reader).cpu())
    out.update({'p':p[:,0].half().cpu(),'v':v[:,0].half().cpu(),'initial_noise_projection':eps_proj.cpu(),
                'initial_input':tuple(z.cpu() if isinstance(z,torch.Tensor) else z for z in first_input),
                'unit_noise':(zp.cpu(),zv.cpu()), 'final_probability':metric(p[:,0],v[:,0],kind,reader).cpu()})
    return p,v,out

def select(bank, smoke):
    rng = np.random.default_rng(110607)
    chosen=[]
    for kind in R.KINDS:
        rs=[r for r in bank if r['kind']==kind]
        groups= [('day',48),('night',48)] if kind=='sleep' else [(None,64)] if kind=='energy' else [(str(n),8) for n in (1,2,3)]
        for group,n in groups:
            rr=rs if group is None else [r for r in rs if r['stratum']==group]
            if kind in R.SLOT and not rr: rr=[r for r in rs if str(r['truth']['count'][1])==group]
            if smoke: n=1 if kind in ('sleep','coal') else 0
            if n:
                ix=np.sort(rng.choice(len(rr),min(n,len(rr)),replace=False))
                chosen.extend(rr[i] for i in ix)
    return chosen

@torch.no_grad()
def main(smoke):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    torch.set_num_threads(4)
    outdir=HERE/('smoke' if smoke else 'readings');outdir.mkdir(parents=True,exist_ok=True)
    bank=torch.load(R.HERE/'readings/bank.pt',map_location='cpu',weights_only=False)
    selected=select(bank,smoke)
    print('selection',[(k,sum(r['kind']==k for r in selected)) for k in R.KINDS],flush=True)
    saved=torch.load(R.HERE/'readings/run.pt',map_location='cpu',weights_only=False)
    states=saved['readers'];del saved
    readers={}
    for key,state in states.items():
        model=S.MLP(state['body.0.weight'].shape[1],{'y':state['heads.y.weight'].shape[0]}).to(CV.DEV)
        model.load_state_dict(state);readers[key]=model.eval()
    model,cfg=CV.IF.load(CV.CKPT);cfg=copy.deepcopy(cfg);cfg['edm']['sampler']['steps']=16
    assert model.denoiser.factorised, 'Physical-only loop requires the reviewed one-way architecture'
    versions={n:p._version for n,p in model.named_parameters()}
    L=dict(np.load(CV.LABELS/'s0_dev_labels.npz'))
    # Official encoder preserves the original fixed-gaze/prefix convention. No reader refitting.
    enc=S.encode(model,L,cfg)
    shapes=[tuple(enc[0][k].shape[1:]) for k in ('p','g','v')]
    rows=[];started=time.monotonic(); shams=[]
    for i,r in enumerate(selected):
        P2,Ps,b,bp,caches,fx=R.pair_state(model,cfg,enc,r)
        A=vector(Ps.p[0].float(),Ps.v[0].float(),r['kind'])
        B=vector(Ps.p[1].float(),Ps.v[1].float(),r['kind'])
        reader=readers[R.SLOT[r['kind']] if r['kind'] in R.SLOT else 'asleep']
        record={'e':r['e'],'j':r['j'],'kind':r['kind'],'stratum':r['stratum'],'truth':r['truth'],
                'delta_norm':float((B-A).norm()),'A':A.cpu(),'B':B.cpu(),'members':[]}
        for member in (0,1):
            a=torch.full((K,1),r['actions'][member],device=CV.DEV,dtype=torch.long)
            mem=model.belief.memory(bp[member:member+1])[:,None].expand(K,-1,-1,-1)
            fix=fx.expand(K,-1)[:,None]
            cache=R.stack(caches[cfg['edm']['inference_context_sigma']][member],K)
            rec={}
            for recipe in ('base5','max20','prefix20'):
                p,v,data=physical(model.denoiser,shapes,a,mem,fix,cache,cfg,r['j'],r['kind'],reader,A,B,recipe)
                rec[recipe]=data
                if recipe=='base5' and member==0 and (i==0 or smoke):
                    with TR.autocast(CV.DEV,cfg):
                        full=M.sample(model.denoiser,shapes,a,mem,fix,cache,cfg,torch.Generator(device=CV.DEV).manual_seed(r['j']))
                    assert torch.equal(p,full[0]) and torch.equal(v,full[2]),'physical-only sampler differs'
                    p1,v1,_=physical(model.denoiser,shapes,a,mem,fix,cache,cfg,r['j'],r['kind'],reader,A,B,'base5',record=False)
                    assert torch.equal(p,p1) and torch.equal(v,v1),'repeat differs'
                    shams.append({'j':r['j'],'full_sample':'bitwise equal','repeat':'bitwise equal'})
            # True-forward-noised starts: valid simulator successor + identical Gaussian noise.
            targets=Ps.p[member:member+1,None].float(),Ps.v[member:member+1,None].float()
            oracle={}
            for recipe in ('base5','max20','prefix20'):
                initp,initv,hat=rec[recipe]['initial_input']
                pp,vv=initp.to(CV.DEV)+targets[0],initv.to(CV.DEV)+targets[1]
                with TR.autocast(CV.DEV,cfg):
                    D,_=M.denoised(model.denoiser,(pp,torch.zeros((K,1,*shapes[1]),device=CV.DEV),vv),
                                  torch.full((K,1),hat,device=CV.DEV),a,mem,fix,cache,
                                  cfg['perception']['periphery']['tanh_clamp'],cfg['edm']['sigma_data'])
                oracle[recipe]={'probability':metric(D[0][:,0],D[2][:,0],r['kind'],reader).cpu(),
                                'projection':((vector(D[0],D[2],r['kind'])-A)*(B-A)).sum(-1).cpu()/(B-A).square().sum().cpu()}
            rec['true_target_start']=oracle;record['members'].append(rec)
        rows.append(record)
        print('done',i+1,'/',len(selected),r['kind'],r['stratum'],'elapsed',round(time.monotonic()-started),flush=True)
        if (i+1)%20==0:
            torch.save({'rows':rows,'shams':shams},outdir/'partial.pt')
    assert all(p._version==versions[n] for n,p in model.named_parameters()),'weights changed'
    pins={str(p.relative_to(TR.ROOT)):sha(p) for p in (Path(__file__),HERE/'PLAN.md',R.HERE/'routes.py',
          R.HERE/'readings/bank.pt',R.HERE/'readings/run.pt',TR.ROOT/CV.CKPT,TR.ROOT/'saccade/model.py')}
    torch.save({'rows':rows,'shams':shams,'pins':pins,'cfg':cfg,'K':K},outdir/'raw.pt')
    (outdir/'identity.json').write_text(json.dumps({'pins':pins,'K':K,'seconds':time.monotonic()-started,'shams':shams},indent=2)+'\n')
    print('complete',outdir,flush=True)

if __name__=='__main__': main('--smoke' in sys.argv)
