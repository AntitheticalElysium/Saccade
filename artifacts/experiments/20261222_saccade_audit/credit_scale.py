"""Is the eye held back by its frozen credit scale and bootstrap cohort, or by the noise in the credit? World 1 at 23.04 M
frames, frozen. Every arm trains on the same 4/5 of episodes and is read on the other 1/5."""
import numpy as np, torch, sys, copy
from pathlib import Path
from saccade.gaze_rollout import LookHead
d=torch.load(Path.home()/'.cache/saccade_runs/audit_w1/bank.pt',weights_only=False); eye=d['eye']; dev='cuda'
X,loc,Y,ep=d['features'],d['loc'],d['credit'].double(),d['episode'].numpy(); K=Y.shape[1]
assert torch.isfinite(X.float()).all(); print('sites',len(X),'episodes',len(np.unique(ep)),'windows labelled',K)
C=Y-Y.mean(1,keepdim=True); un=K/(K-1)                                       # unbiased variance over windows
rms=(C.square().mean((0,1))*un).sqrt(); old=eye['scale'].cpu().double()
anchor=eye['anchor']; ay=anchor[1].double(); ay=ay-ay.mean(1,keepdim=True)
print('credit rms now (outcome, visual)',rms.numpy().round(5),'frozen scale',old.numpy().round(5),'ratio',(rms/old).numpy().round(2),'anchor rms',ay.square().mean((0,1)).sqrt().numpy().round(5))
for j,n in enumerate(('outcome','visual')):
    s=C[...,j].square().sum(1); print(n,'share of squared credit in the top 1%/5% sites',*(round(float(s.sort(descending=True).values[:int(len(s)*q)].sum()/s.sum()),3) for q in (.01,.05)))
rng=np.random.default_rng(0); e=rng.permutation(np.unique(ep)); test=np.isin(ep,e[:len(e)//5]); val=np.isin(ep,e[len(e)//5:3*len(e)//10])
T,Vv,F=(np.flatnonzero(m) for m in (test,val,~test&~val)); FA=np.flatnonzero(~test); print('fit/val/test sites',len(F),len(Vv),len(T))
mean,std=eye['mean'].to(dev),eye['std'].to(dev)
def predict(head,ix,mean,std):
    with torch.no_grad(): return torch.cat([head((X[ix[i:i+256]].to(dev).float()-mean)/std).cpu().double() for i in range(0,len(ix),256)])
def read(head,ix,scale,mean=mean,std=std,temp=.125):
    p=predict(head,ix,mean,std); at=p.gather(1,loc[ix][...,None].expand(-1,-1,2)); at=at-at.mean(1,keepdim=True); c=C[ix]
    ev=1-((at*scale-c)**2).sum((0,1))/c.square().sum((0,1)); r=(at*c).sum((0,1))/(at.square().sum((0,1))*c.square().sum((0,1))).sqrt().clamp_min(1e-12)
    prob=(p.sum(-1)/temp).softmax(-1); v=(prob.gather(1,loc[ix])[...,None]*c).sum(1)*48/(K-1)     # value over uniform looks
    ue=ep[ix]; g=np.unique(ue); m=np.stack([[v[ue==q].sum(0).numpy(),] for q in g])[:,0]; n=np.array([(ue==q).sum() for q in g])
    b=np.random.default_rng(1).integers(len(g),size=(2000,len(g))); bs=m[b].sum(1)/n[b].sum(1)[:,None]; tot=(bs/rms.numpy()).sum(1)
    eff=float((-(prob*prob.clamp_min(1e-30).log()).sum(-1)).exp().mean())
    return dict(ev=ev.numpy().round(3),r2=(r*r).numpy().round(3),value=v.mean(0).numpy().round(5),lo=np.quantile(bs,.05,0).round(5),hi=np.quantile(bs,.95,0).round(5),
                sum_in_rms=(round(float((v.mean(0)/rms).sum()),3),*np.quantile(tot,(.05,.95)).round(3)),windows=round(eff,1)),v
def show(n,r): print(f'{n:46s}',' '.join(f'{k}={v}' for k,v in r.items()),flush=True)
def new(state=None):
    torch.manual_seed(0); h=LookHead(X.shape[-1]).to(dev)
    if state is not None: h.load_state_dict(state)
    return h
for n in ('published','candidate'): show(n+' (as served by the run)',read(new(eye[n]),T,old)[0])
for t in (.25,.5,1.): show(f'candidate, temperature {t}',read(new(eye['candidate']),T,old,temp=t)[0])
s=eye['settings']; anc=[z.to(dev).float() for z in anchor]; anc[1]=anc[1]-anc[1].mean(1,keepdim=True)
def fit(head,ix,scale,steps,use_anchor,k=4,mean=mean,std=std,opt=None,lr=2e-4,batch=32,val=None,name='',wd=.05):
    o=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=wd)
    if opt is not None: o.load_state_dict(copy.deepcopy(opt))
    gen=torch.Generator().manual_seed(3); sc=scale.to(dev).float(); best=None
    for i in range(steps):
        def part(x,l,t):
            p=head((x-mean)/std).gather(1,l[...,None].expand(-1,-1,2)); return ((p-p.mean(1,keepdim=True)-(t-t.mean(1,keepdim=True))/sc)**2).mean()
        j=torch.from_numpy(ix)[torch.randint(len(ix),(batch//2 if use_anchor else batch,),generator=gen)]
        loss=part(X[j].to(dev).float(),loc[j][:,:k].to(dev),Y[j][:,:k].to(dev).float())
        if use_anchor:
            j=torch.randint(len(anc[0]),(batch//2,),generator=gen).to(dev); loss=.5*(loss+part(anc[0][j],torch.arange(49,device=dev).expand(len(j),-1),anc[1][j]))
        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); o.step()
        if val is not None and (i+1)%100==0:
            p=predict(head,val,mean,std).gather(1,loc[val][...,None].expand(-1,-1,2)); p=p-p.mean(1,keepdim=True)
            l=float((((p-C[val]/scale)**2).mean((0,1))).sum())
            if best is None or l<best[0]: best=(l,i+1,copy.deepcopy(head.state_dict()))
    if best: head.load_state_dict(best[2]); print('   chosen step',best[1],'of',steps,'val',round(best[0],4))
    return head
N=2000; out={}
for name,scale,use,start in (('continue: frozen scale, bootstrap cohort',old,True,True),('continue: frozen scale, no cohort',old,False,True),
                       ('continue: current scale, bootstrap cohort',rms,True,True),('continue: current scale, no cohort',rms,False,True)):
    h=new(eye['candidate'])
    if scale is rms:                                                         # same function in the new units
        with torch.no_grad(): h.head[-1].weight.mul_((old/rms).to(dev).float()[:,None]); h.head[-1].bias.mul_((old/rms).to(dev).float())
    show('   before: '+name,read(h,T,scale)[0]) if scale is rms and use else None
    fit(h,FA,scale,N,use,opt=eye['optimizer']); r,out[name]=read(h,T,scale); show(name,r)
x=X[F].float(); m2,s2=x.mean((0,1)).to(dev),x.std((0,1)).clamp_min(.02).to(dev); del x
for wd in (.05,1.):
    h=fit(new(),F,rms,8000,False,k=K,mean=m2,std=s2,val=Vv,lr=5e-4,batch=64,wd=wd); r,out['fresh']=read(h,T,rms,m2,s2); show(f'fresh head, all {K} windows, wd {wd}',r)
h=fit(new(eye['candidate']),F,old,8000,False,k=K,val=Vv,lr=5e-4,batch=64); show('candidate continued, all windows, frozen scale',read(h,T,old)[0])
for a,b in (('continue: current scale, no cohort','continue: frozen scale, bootstrap cohort'),('fresh','continue: frozen scale, bootstrap cohort')):
    v=(out[a]-out[b])/rms; ue=ep[T]; g=np.unique(ue); m=np.array([v[ue==q].sum(0).numpy() for q in g]); n=np.array([(ue==q).sum() for q in g])
    i=np.random.default_rng(2).integers(len(g),size=(4000,len(g))); q=m[i].sum(1)/n[i].sum(1)[:,None]; q=np.c_[q,q.sum(1)]
    print(a,'minus',b,'value in rms units (outcome, visual, sum)',np.r_[v.mean(0).numpy(),v.sum(1).mean()].round(3),np.quantile(q,(.05,.95),0).round(3).tolist())
