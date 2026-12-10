"""Fresh frozen TRAIN features; verify exact cache coordinates and no future input."""
from common import *
import argparse,time,gc
from torch.nn import functional as F
@torch.no_grad()
def run():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True,choices=(1,2));seed=a.parse_args().seed;settings()
    tape=load(ORI/'train_tape.pt');N=len(tape['length']);labels=load(POOL/'labels.pt');data=load(MEM/'data.pt');f=POOL/'tokens.f16';assert data['complete']
    assert f.stat().st_size==data['token_fingerprint']['size'] and f.stat().st_mtime_ns==data['token_fingerprint']['mtime_ns'];assert data['token_fingerprint']['sha256']==json.loads((POOL/'manifest.json').read_text())['tokens_sha256']
    panel=load(BASE/'panel.pt');assert not set(tape['episode_id'])&{r['episode_id'] for r in panel['roots']};tokens=np.memmap(f,mode='r',dtype=np.float16,shape=tuple(data['shape']))
    src=pins([*identities(),Path(__file__),PARENTS[seed],ORI/'train_tape.pt',ORI/'current.npy',ORI/'successor.npy',MEM/'data.pt',POOL/'labels.pt',POOL/'manifest.json',BASE/'panel.pt'])
    dest=OUT/f'features_s{seed}.json'
    if dest.exists():assert json.loads(dest.read_text())['source_sha256']==src;return
    OUT.mkdir(parents=True,exist_ok=True);maps={k:np.lib.format.open_memmap(OUT/f'{k}_s{seed}.npy',mode='w+',dtype=np.float16,shape=shape) for k,shape in dict(belief=(N,81,256),action_belief=(N,256),after=(N,81,192)).items()}
    current=np.load(ORI/'current.npy',mmap_mode='r');future=np.load(ORI/'successor.npy',mmap_mode='r');w=world(seed);before=digest(w);begin=time.time();causal=None
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in w.modules())
    for L in range(8,16):
        which=torch.where(tape['length']==L)[0]
        for ix in which.split(64):
            fr=[];ac=[]
            for row,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):
                fr.append(torch.from_numpy(np.array(tokens[row,s+15-L:s+15])));ac.append(labels['actions'][row,s+15-L:s+15])
            ctx=torch.stack(fr);assert torch.equal(ctx[:,-1],torch.from_numpy(np.array(current[ix.numpy()])))
            expected=np.stack([tokens[r,s+15] for r,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist())]);assert np.array_equal(expected,future[ix.numpy()])
            fr=ctx.float().cuda();fr=torch.cat([fr,torch.zeros_like(fr[:,:1])],1);ac=F.pad(torch.stack(ac).cuda(),(0,1));b,h=w.backbone_full(fr,ac);after=F.layer_norm(w.reference(fr,ac,b,h)[:,L-1].float(),(192,))
            maps['belief'][ix.numpy()]=b[:,L-1].half().cpu().numpy();maps['action_belief'][ix.numpy()]=h[:,L-1].half().cpu().numpy();maps['after'][ix.numpy()]=after.half().cpu().numpy()
            if causal is None:
                y=fr.clone();y[:,-1]=1.2345;bb,_=w.backbone_full(y,ac);causal=float((bb[:,L-1]-b[:,L-1]).abs().max());assert causal==0
        print(json.dumps(dict(stage='frozen_generation_features',seed=seed,length=L,done=int((tape['length']<=L).sum()),total=N,seconds=time.time()-begin)),flush=True)
    for m in maps.values():m.flush()
    assert digest(w)==before and all(p.grad is None and not p.requires_grad for p in w.parameters())
    split=np.asarray(tape['split']);fit=np.where(split=='FIT')[0];after=maps['after'];ss=0.;mass=0.
    for ix in np.array_split(fit,64):
        wt=tape['weight'][torch.from_numpy(ix)].double().numpy();res=future[ix].astype(np.float32)-after[ix].astype(np.float32);ss+=float((np.mean(res.astype(np.float64)**2,axis=(1,2))*wt).sum());mass+=float(wt.sum())
    scale=(ss/mass)**.5/.5;assert np.isfinite(scale) and scale>0
    meta=dict(complete=True,seed=seed,N=N,scale=scale,weighted_FIT_residual_RMS=scale*.5,precision='FP32/IEEE extraction; shared FP16 cache',
        world_digest_before=before,world_digest_after=digest(w),BN_modules=0,causal_dummy_effect=causal,TRAIN_DEV_episode_overlap=0,
        file_sha256=pins([OUT/f'{k}_s{seed}.npy' for k in maps]),source_sha256=src,seconds=time.time()-begin)
    write(dest,meta);print(json.dumps(meta),flush=True)
if __name__=='__main__':run()
