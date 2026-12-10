"""Frozen FIT/DEV anchored-consequence features after the matched continuations."""
from context_world import *
import argparse,gc,time
@torch.no_grad()
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(1,2));p.add_argument('--arm',choices=('parent','short15','long63'),required=True);a=p.parse_args();settings()
    path=PARENTS[a.seed] if a.arm=='parent' else OUT/f'training/s{a.seed}_{a.arm}/pi_u3000.pt';dest=OUT/f'belief/{a.arm}_s{a.seed}.pt'
    tape_path=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/train_tape.pt';tape=load(tape_path);ids=torch.where(tape['length']==15)[0];labels=load(POOL/'labels.pt');data=load(OUT/'data.pt')
    tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(data['shape']));dev=load(OUT/'evaluation/tokens.pt')['tokens'];facts=load(OUT/'evaluation/frames_truth.pt');acts=facts['actions'];N=len(ids);R=len(dev)
    src=pins([*sources(),Path(__file__),path,tape_path,POOL/'labels.pt',OUT/'data.pt',OUT/'evaluation/tokens.pt',OUT/'evaluation/frames_truth.pt'])
    if dest.exists():assert load(dest)['source_sha256']==src;return
    w=world(a.seed,path).eval();before=digest(w);length=tape['start'][ids]+15;result={};begin=time.time()
    for cap in (15,63):
        tr=dict(belief_hud=torch.empty(N,18,256,dtype=torch.float16),action_belief=torch.empty(N,256,dtype=torch.float16));de=dict(belief_hud=torch.empty(R,16,18,256,dtype=torch.float16),action_belief=torch.empty(R,16,256,dtype=torch.float16))
        use=length.clamp(max=cap)
        for L in sorted(set(use.tolist())):
            which=torch.where(use==L)[0]
            for loc in which.split(32):
                ix=ids[loc];fr=[];ac=[]
                for row,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):
                    end=s+15;fr.append(torch.from_numpy(np.array(tokens[row,end-L:end])));ac.append(labels['actions'][row,end-L:end])
                fr=torch.stack(fr).float().cuda();fr=torch.cat([fr,torch.zeros_like(fr[:,:1])],1);ac=F.pad(torch.stack(ac).cuda(),(0,1));b,h=w.backbone_full(fr,ac)
                tr['belief_hud'][loc]=b[:,-2,63:].half().cpu();tr['action_belief'][loc]=h[:,-2].half().cpu()
        for i in range(0,R,8):
            for k in range(16):
                end=63+k;fr=dev[i:i+8,end-cap:end].float().cuda();fr=torch.cat([fr,torch.zeros_like(fr[:,:1])],1);ac=F.pad(acts[i:i+8,end-cap:end].cuda(),(0,1));b,h=w.backbone_full(fr,ac)
                de['belief_hud'][i:i+8,k]=b[:,-2,63:].half().cpu();de['action_belief'][i:i+8,k]=h[:,-2].half().cpu()
        result[str(cap)]=dict(train=tr,dev=de,train_length=use);print(json.dumps(dict(stage='memory_belief_features',seed=a.seed,arm=a.arm,cap=cap,seconds=time.time()-begin)),flush=True)
    assert digest(w)==before;save(dest,dict(complete=True,seed=a.seed,arm=a.arm,indices=ids,results=result,world_digest_before=before,world_digest_after=digest(w),source_sha256=src,seconds=time.time()-begin))
if __name__=='__main__':run()
