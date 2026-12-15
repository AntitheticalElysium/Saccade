"""Differentiate an independent event-by-event writer and compare with the training chunk."""
import json
import numpy as np
import torch
from saccade import model as M, train as T
from .bank import install
from .train_arm import OUT,HIST,load

def main():
    torch.set_num_threads(2);torch.manual_seed(993)
    results={}
    for mode,d in [('orthogonal',256),('mub',16),('haar',16),('root',256),('mub_min',16),('balanced_min',16)]:
        cfg=T.load_cfg();world=M.M0(cfg);world.load_state_dict(load(HIST/'native/weights.pt')['model']);mem=install(world.denoiser.place,mode,d); st=mem.empty(2,8,'cpu')
        # 32 different tags and repeat queries; the second lane changes episode
        # before the carry boundary. The last real frames belong to an old address.
        L=60;P=8;b=2;s=2
        t=torch.arange(L)[None,:].expand(b,L)-P;valid=t>=0
        uid=torch.where(valid,torch.tensor([[1],[2]]),-1);uid[1,34:]=3
        at=t.clamp_min(0)%22;pos=torch.stack((at%9,at//9),-1)
        fix=torch.randint(1,8,(b,L,2));h=torch.randn(b,L,M.NT,256).bfloat16().float().requires_grad_()
        run=mem.run(st,pos,t,fix,uid,valid,P);run.aligned=None;run.unsupported.zero_()
        for j in range(s+1):out=mem.chunk(j,h,run)
        fun=lambda x:(x[:,8:]*importance).sum()
        importance=torch.randn_like(out[:,8:])*1.e-3
        params=[h,mem.stores[s].phi_v.weight,mem.stores[s].w_head.weight,mem.stores[s].W1.weight,mem.stores[s].W2_0]
        g=torch.autograd.grad(fun(out),params)
        learned=mem.feature(s,mem.location.phase(pos))
        value=mem.value(s,h,fix);wgt=mem.weight(s,value)
        scans=[]
        for lane in range(b):
            indices={};sums={};matrix={};assigned={};row=[]
            for j in range(L):
                u=int(uid[lane,j]);k=tuple(pos[lane,j].tolist());ids=indices.setdefault(u,{})
                if k not in ids:ids[k]=len(ids)
                i=ids[k];z=mem.address_codes
                leave=j-mem.window-1
                if leave>=P and u==int(uid[lane,leave]) and u>=0:
                    old=ids[tuple(pos[lane,leave].tolist())];w=wgt[lane,leave]
                    sw=sums.get((u,old),0.)+w;sums[u,old]=sw
                    if z is None:
                        cur=matrix.get((u,old),torch.zeros_like(value[lane,j]))
                        matrix[u,old]=cur+w/sw*(value[lane,leave]-cur)
                    else:
                        before=matrix.get(u,torch.zeros((d,value.shape[-1])))
                        if (u,old) not in assigned:
                            code_id=old
                            if mode.endswith("_min") and old>=d:
                                start=old//d*d; used={v for (e,i),v in assigned.items() if e==u and i//d==old//d}
                                choices=[a for a in range(start,min(start+d,len(z))) if a not in used]
                                with torch.no_grad():code_id=choices[int(((z[choices]@before-value[lane,leave])**2).sum(-1).argmin())]
                            assigned[u,old]=code_id
                        direction=z[assigned[u,old]]
                        err=value[lane,leave]-direction@before
                        matrix[u]=before+(w/sw)*direction[:,None]*err[None,:]
                prior=learned[lane,j]@mem.stores[s].W2_0.T
                if (u,i) in sums:
                    f=sums[u,i]*learned[lane,j].square().sum()
                    v=matrix[u,i] if z is None else z[assigned[u,i]]@matrix[u]
                    prior=(mem.lam*prior+f*v)/(mem.lam+f)
                row.append(prior)
            scans.append(torch.stack(row))
        reference=torch.stack(scans)
        independent=torch.autograd.grad(fun(reference),params)
        rel=lambda x,y:float(((x-y).double().norm()/y.double().norm().clamp_min(1e-12)).detach())
        report=dict(forward=rel(out[:,8:],reference[:,8:]),gradients=[rel(x,y) for x,y in zip(g,independent)])
        assert report['forward']<2e-5 and max(report['gradients'])<.006,(mode,report)
        results[mode]=report
    (OUT/'bank_gradients.json').write_text(json.dumps(results,indent=2)+'\n');print(results)
if __name__=='__main__':main()
