"""Inspect direct attention on offered rays only. Never change activations.
Additional analysis after seeing the aggregate image regression.
"""
from startup import *
import pictures17 as Q
import drawing as G


def observe(targets):
    """Q.Grader presents one target frame, eight parallel levels of signal.
    Save compact summaries for the pure noise query. Labels are matched offline.
    """
    class Observer(Q.Active):
        def __init__(self,draw,ix,meta):
            super().__init__(draw,ix,meta)
            self.number=len(targets)
            self.cells=draw.oldcell[ix[0]]
            self.lag=draw.snapshot["lag"][ix[0],P,:len(self.cells)]
            self.stats=[]
            targets.append((self.cells,self.lag,self.stats))

        def __call__(self,i,x):
            result=super().__call__(i,x)
            if i%2:
                return result
            assert x.shape[:2]==(8,9)
            q=x[:1,-1:,:81]
            m=self.m
            what,rate,none=G.ask(m.question,q,m.enabled)
            pos=(m.focus+8*m.direction(m.question.norm(q.float())).float()).clamp(-64,128)
            d=F.pad(m.rays,(0,1),value=1.)[None,None,:,None]*pos[...,None]
            query=G.cat((what,d,rate[...,None],torch.ones_like(rate[...,None]),none[...,None],torch.zeros_like(none[...,None])))
            dt=self.values[i//2].dtype
            key=G.cat((self.key[0].to(dt),self.meta[0,-1].to(dt)))
            with same(q):
                p=(query[0,0].to(dt).float()@key.float().T).softmax(-1)
                # Each head's mass on each old patch for each of the 81 new cells.
                n,k=self.cells.shape
                w=p[...,:n*k].unflatten(-1,(n,k))[...,1:]
                conditional=w/w.sum(-1,keepdim=True).clamp_min(1.e-30)*(k-1)
                # Comparison to equal shares within the same date. Keep mass separately.
                share=conditional.mean(1).half()
                mass=w.mean(1)
                self.stats.append((share,mass,1-p[...,-1].mean(1),w.sum((-1,-2)).mean(1)))
            return result
    return Observer


def evaluate(observers,observations,k):
    """Match labels after all predictions for these offers. The old eligible positions are set by temporal sampling only."""
    choices=Q.samples()
    assert len(observers)==2*len(observations)
    results=[]
    for z,row in enumerate(observations):
        m,t=map(int,(row["id"][0,0],row["time"][0,0]))
        for which in range(2):
            cells,lag,stats=observers[z*2+which]
            assert len(stats)==4
            c=cells[:,1:].cpu().numpy()
            s=(k-lag.cpu().numpy())[:,None]
            # Only a fraction of the 128 old dates may be populated on early steps.
            active=np.arange(len(c))<k-1
            key=s*81+c
            dest=[]
            for r in np.flatnonzero((row["offered"][0]>0)&np.isin(row["kind"][0],[1,4])):
                at,b=np.nonzero(np.isin(key,choices[m,t,r])&active[:,None])
                assert len(at)>=1
                for i,j in zip(at,b):
                    dest.append((int(r),int(i),int(j)))
            if not dest:
                continue
            ids0,a,b=torch.as_tensor(dest,device=DEV).T
            for n,(share,mass,used,old) in enumerate(stats):
                info=torch.stack([ids0.float(),share[ids0,a,b].float(),mass[ids0,a,b],used[ids0],old[ids0]],1).cpu().numpy()
                results.extend([m,t,which,n,*o] for o in info)
    observers.clear()
    return results

