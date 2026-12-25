"""The control "another world's past", with eight other worlds instead of one (monitor worlds; made after the judged worlds were read). Is what is brought back a sign that something
good comes? Within one world; 0.5: none.    ./run.sh craftax|maze donors.py"""
import sys, numpy as np, torch
import gather as G, panel as P
w=sys.argv[1]; pasts=G.load(w,"trained","monitor"); st=P.Stats(pasts); size=lambda x:x["name"].split(":")[0] if w=="maze" else ""
cues=("sight","felt","belief"); got={c:[] for c in cues}; now=[]; who=[]
with torch.no_grad():
    for n,x in enumerate(pasts):
        q=P.question(x,st,w,n,every=2 if w=="craftax" else 1)
        if q is None: continue
        x,t,d,ok,_=q; c=P.codes(x,st); now.append(P.followed(x)[0][t]); who.append(torch.full_like(t,n))
        others=[pasts[(n+j*5+1)%len(pasts)] for j in range(40) if size(pasts[(n+j*5+1)%len(pasts)])==size(x) and (n+j*5+1)%len(pasts)!=n][:8]
        per={k:[] for k in cues}
        for y in others:
            y={k:v.to("cuda") if torch.is_tensor(v) else v for k,v in y.items()}; y["kind"]=y["kind"].long(); e=P.codes(y,st); good=P.followed(y)[0]
            then=(torch.arange(len(y["xy"]),device="cuda")<=t[:,None]-P.LAG)&~good.isnan()
            for k in cues:
                a=P.sights(c["cells"][t],e["cells"],t,"displaced-rare") if k=="sight" else c[k][t]@e[k].T
                per[k].append(good[a.masked_fill(~then,-torch.inf).argmax(1)])
        for k in cues: got[k].append(torch.stack(per[k],1))
now,who=torch.cat(now).cpu().numpy(),torch.cat(who).cpu().numpy()
def tells(x):
    out=[]
    for n in np.unique(who):
        a,b=x[(who==n)&(now==1)],x[(who==n)&(now==0)]
        if len(a) and len(b): out.append((len(a)*len(b),(a[:,None]>b).sum()+.5*(a[:,None]==b).sum()))
    o=np.array(out,float); i=np.random.default_rng(0).integers(len(o),size=(2000,len(o))); v=o[i,1].sum(1)/o[i,0].sum(1)
    return o[:,1].sum()/o[:,0].sum(),*np.percentile(v,[2.5,97.5])
for k in cues:
    g=torch.cat(got[k]).cpu().numpy(); one=np.array([tells(g[:,j])[0] for j in range(g.shape[1])])
    print(f"{w:8s}{k:8s} eight other worlds, one at a time: {one.mean():.3f} (from {one.min():.2f} to {one.max():.2f})")
