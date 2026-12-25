"""What each kind of world shows a learner: new ground per step, how deep a life gets, deaths. Data only."""
import numpy as np, glob, os, json
from pathlib import Path
ROW,COL=np.meshgrid(np.arange(-3,4),np.arange(-4,5),indexing='ij'); VIEW=np.stack([ROW.ravel(),COL.ravel()],1)
def newcells(pos):                                             # in-map cells first seen at each frame of a world
    seen=np.zeros((64,64),bool); n=np.zeros(len(pos),int); v=pos[:,None]+VIEW
    for t in range(len(pos)):
        c=v[t]; c=c[((c>=0)&(c<64)).all(1)]; k=~seen[c[:,0],c[:,1]]; n[t]=k.sum(); seen[c[:,0],c[:,1]]=True
    return n
rows=[]
src=[('yields',f) for f in glob.glob('artifacts/experiments/20261218_phase2/run/meta*.npz')]+[('clocks+damage',f) for f in glob.glob(os.path.expanduser('~/.cache/saccade_runs/20261220_law_demand/data/meta*.npz'))]
for kind,f in src:
    a={k:v for k,v in np.load(f).items() if k in('pos','length','first','done','life','reward','variant','eps')}
    for i in range(24):
        L=a['length'][i]; rows.append(dict(kind=kind if a['variant'][i] else 'standard',eps=float(a['eps'][i]),new=newcells(a['pos'][i,:L].astype(int)),life=a['life'][i,:L],r=a['reward'][i,:L],done=a['done'][i,:L]))
print('persistent worlds',len(rows),{k:sum(r['kind']==k for r in rows) for k in ('standard','yields','clocks+damage')})
lab=np.load('artifacts/eda/s0/s0_train_labels.npz'); P=lab['s_pos'].astype(int); off=np.r_[0,np.cumsum(lab['ep_T']+1)]
rng=np.random.default_rng(0); pick=rng.choice(len(lab['ep_T']),1500,replace=False)
old=[newcells(P[off[e]:off[e+1]]) for e in pick]; o=np.concatenate(old)
print(f"\nNEW GROUND  old single lives: {o.mean():.2f} new cells per frame; frames showing any new cell {100*(o>0).mean():.0f}%")
for H in (1250,2500,5000):
    x=[r['new'][:H] for r in rows]; l=[r['life'][:H] for r in rows]; X,Lf=np.concatenate(x),np.concatenate(l); f=Lf==1
    print(f"worlds of {H}: {X.mean():.2f} per frame, any new {100*(X>0).mean():.0f}%  | first life {X[f].mean():.2f} ({100*f.mean():.0f}% of frames), later lives {X[~f].mean():.2f}")
per=lambda x:x.sum()/1e6
T=25.6e6
for name,share in (('single lives only',1.),('half and half',.5),('persistent 2,500 only',0.)):
    x=np.concatenate([r['new'][:2500] for r in rows]).mean(); print(f'  {name}: {T*(share*o.mean()+(1-share)*x)/1e6:.0f} M first sightings of a cell in 25.6 M frames')
print('\nPLAY (first 2,500 steps; the two careful players, 10% and 25% random)')
def lives(r,H=2500):
    out=[]; l=r['life'][:H]
    for k in np.unique(l):
        m=l==k; R=r['r'][:H][m]; out.append((m.sum(),(R>.5).sum(),bool(r['done'][:H][m].any())))
    return out
for kind in ('standard','yields','clocks+damage'):
    z=[r for r in rows if r['kind']==kind and r['eps']<.3]; q=[u for r in z for u in lives(r)]; n=np.array([u[0] for u in q]); a=np.array([u[1] for u in q])
    print(f"{kind:14s} worlds {len(z):3d} | lives per world {len(q)/len(z):.1f} | median life {np.median(n):.0f} | rewards (achievements) per 1,000 steps {1000*a.sum()/n.sum():.1f} | per life mean {a.mean():.1f}, best tenth {np.percentile(a,90):.0f} | steps spent beyond 12 achievements {100*sum(max(0,(np.cumsum(r['r'][:2500][r['life'][:2500]==k]>.5)>=12).sum()) for r in z for k in np.unique(r['life'][:2500]))/n.sum():.0f}%")
