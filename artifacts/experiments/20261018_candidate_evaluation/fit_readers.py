"""Frozen CUDA feature extraction + deterministic anchored ridge; no world training."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import gc,json,time
import numpy as np
import torch
from common import ROOT,HERE,OUT,NAMES,K,load,write,sha,summarize
import dv16 as DV
import multihorizon as MH
import direct_train as BASE
import direct_data as DATA

MH.ANCHOR=True

def health(hud,head):
    x=hud.flatten(-2).float()
    z=((x-head['mu'])/head['sd']).double()
    return (torch.cat([z,torch.ones(*z.shape[:-1],1,dtype=torch.float64)],-1)@head['w'].double())[...,0].float()

def ridge_identity_check():
    g=torch.Generator().manual_seed(991);x=torch.randn(101,9,generator=g).double();y=torch.randn(101,12,generator=g).double()
    a=torch.zeros(9,9,dtype=torch.float64);b=torch.zeros(9,12,dtype=torch.float64)
    for xx,yy in zip(x.split(17),y.split(17)):a+=xx.T@xx;b+=xx.T@yy
    direct=torch.linalg.solve(x.T@x+.101*torch.eye(9),x.T@y)
    chunk=torch.linalg.solve(a+.101*torch.eye(9),b)
    error=float((direct-chunk).norm()/direct.norm());assert error<1e-12
    return error

def train_targets(tokens,rr,ss):
    y=torch.empty(len(rr),18,len(K),192,dtype=torch.float16)
    for i,(r,s) in enumerate(zip(rr.tolist(),ss.tolist())):
        y[i]=torch.from_numpy(np.array(tokens[r,s+7+np.array(K),63:81])).permute(1,0,2)
    return y.flatten(2)

@torch.inference_mode()
def encode_roots(roots):
    path=OUT/'root_tokens.pt'
    if path.exists():return load(path)['tokens']
    enc=DV.RS.Encoder();result=[]
    for i,r in enumerate(roots['rows']):
        result.append(enc.recontext(enc.content(r['frames'])).half().cpu())
    t=torch.stack(result)
    torch.save(dict(tokens=t,roots_sha256=sha(OUT/'roots.pt')),path)
    del enc;gc.collect();torch.cuda.empty_cache()
    return t

def train_sources():
    ledger=[json.loads(x) for x in DATA.LEDGER.read_text().splitlines()]
    return ledger

@torch.inference_mode()
def run():
    begin=time.time();torch.set_num_threads(4);torch.manual_seed(20261018)
    assert torch.cuda.is_available()
    config=BASE.settings();roots=load(OUT/'roots.pt');rt=encode_roots(roots)
    bank=load(DV.A5.BASE/'snap_bank_readers.pt');hud=bank['heads']['hud']
    from decision_proxies import hud_health
    check_full=torch.zeros(2,81,192);check_full[:,63:]=rt[:2,-1,63:].float()
    assert torch.equal(health(check_full[:,63:],hud),hud_health(check_full,hud))
    algebra=ridge_identity_check()
    manifest,windows,actions,tokens=BASE.load_data()
    g=torch.Generator().manual_seed(20261054)
    rr=torch.randint(tokens.shape[0],(30000,),generator=g);ss=torch.randint(0,41,(30000,),generator=g)
    target=train_targets(tokens,rr,ss)
    ledger=train_sources()
    if not (OUT/'reader_train_ids.pt').exists():
        torch.save(dict(trajectory=rr,start=ss,episode_ids=[ledger[int(i)]['episode_id'] for i in rr],
            pool_contract=manifest['contract_id']),OUT/'reader_train_ids.pt')
    sources=[HERE/'PROTOCOL.md',HERE/'fit_readers.py',HERE/'common.py',ROOT/'artifacts/experiments/20261015_whiteboard/multihorizon.py',
        ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py',DATA.POOL/'manifest.json',DATA.LEDGER,
        OUT/'reader_train_ids.pt',OUT/'root_tokens.pt']
    pins={str(p.relative_to(ROOT)):sha(p) for p in sources}
    h0=health(rt[:,-1,63:].float(),hud)
    for name in NAMES:
        dest=OUT/f'reader_{name}.pt'
        if dest.exists():
            old=load(dest);assert old['source_sha256']==pins,'source changed; do not silently resume';continue
        t0=time.time();kind,ckpt,_=DV.WORLDS[name]
        w=DV.load_world(kind,ckpt);w.requires_grad_(False)
        weightpath=DV.A5.BASE/('paired_event/training/paired_u0000.pt' if ckpt is None else f'transport/{ckpt}')
        weightsha=sha(weightpath)
        torch.cuda.reset_peak_memory_stats();Xs=[]
        for b0 in range(0,len(rr),64):
            rs=list(zip(rr[b0:b0+64].tolist(),ss[b0:b0+64].tolist()))
            fr=torch.stack([torch.from_numpy(np.array(tokens[r,s:s+8])) for r,s in rs]).float()
            ac=torch.stack([actions[r,s:s+8] for r,s in rs])
            b,a=MH.features(w,fr,ac,config);x=MH.design(b,a,fr[:,7,63:]).half().cpu();Xs.append(x)
            if b0%4096==0:print(json.dumps(dict(stage='reader_features',name=name,done=b0+len(rs),total=len(rr),seconds=round(time.time()-t0,1))),flush=True)
        X=torch.cat(Xs);del Xs;d=X.shape[-1];assert d==723
        gram=torch.zeros(d,d,dtype=torch.float64,device='cuda');cross=torch.zeros(d,len(K)*192,dtype=torch.float64,device='cuda')
        for b0 in range(0,len(rr),2048):
            x=X[b0:b0+2048].flatten(0,1).cuda().double();y=target[b0:b0+2048].flatten(0,1).cuda().double()
            gram+=x.T@x;cross+=x.T@y
        lam=1e-3*len(rr)*18
        coefficients=torch.linalg.solve(gram+lam*torch.eye(d,device='cuda',dtype=torch.float64),cross).float().reshape(d,len(K),192)
        del gram,cross,x,y,X;gc.collect();torch.cuda.empty_cache()
        risk=torch.empty(200,17);predhealth=torch.empty(200,17,len(K));tick=time.time()
        for i,r in enumerate(roots['rows']):
            ac=torch.stack([torch.cat([r['led'][1:8],torch.tensor([a])]) for a in range(17)])
            b,a=MH.features(w,rt[i][None].expand(17,-1,-1,-1).float(),ac,config)
            x=MH.design(b,a,rt[i][7,63:][None].expand(17,-1,-1).float())
            hh=[]
            for ki in range(len(K)):
                hh.append(health((x@coefficients[:,ki]).cpu(),hud))
            hh=torch.stack(hh,-1);predhealth[i]=hh;risk[i]=(h0[i]-hh).clamp_min(0).amax(-1)
        torch.cuda.synchronize();timing=dict(total_seconds=time.time()-t0,evaluation_seconds=time.time()-tick,
            peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,scope='load excluded from feature t0 only in metadata; not warm controller latency')
        res,details=summarize(risk,roots)
        result=dict(name=name,coefficients=coefficients.cpu(),risk=risk,predicted_health=predhealth,root_health=h0,
            horizons=K,summary=res,choices=details,train_ids_sha256=sha(OUT/'reader_train_ids.pt'),source_sha256=pins,
            checkpoint=str(weightpath.relative_to(ROOT)),checkpoint_sha256=weightsha,
            timing=timing,algebra_relative_error=algebra,world_training=False)
        torch.save(result,dest);write(OUT/f'reader_{name}.json',dict(name=name,summary=res,timing=timing,checkpoint_sha256=weightsha))
        assert sha(weightpath)==weightsha
        print(json.dumps(dict(stage='reader_complete',name=name,summary=res,timing=timing)),flush=True)
        del w,b,a,x,coefficients,result;gc.collect();torch.cuda.empty_cache()
    write(OUT/'readers_complete.json',dict(complete=True,names=list(NAMES),elapsed_seconds=time.time()-begin,source_sha256=pins))
    print(json.dumps(dict(stage='all_readers_complete',seconds=time.time()-begin)),flush=True)

if __name__=='__main__':run()
