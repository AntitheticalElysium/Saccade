"""What stored points cover of a revisited view, and how the camera moves (data only)."""
import numpy as np, glob, os
fs=sorted(glob.glob(os.path.expanduser('~/.cache/saccade_runs/20261222_maze_3d/raw/raw-*.npz'))); a=np.load(fs[0]); print(fs)
F=32/np.tan(np.radians(40)); C=32.
px=7*np.arange(9)+3.5; ray=np.stack([np.tile((px-C)/F,9),np.repeat(-(px-C)/F,9),-np.ones(81)],1)
mv=[]
for j in range(24):
    cam,R=a[f'{j}_cam'],a[f'{j}_rot'].reshape(-1,3,3); fwd=-R[:,:2,2]; fwd=fwd/np.linalg.norm(fwd,axis=1,keepdims=True); d=np.diff(cam[:,:2],axis=0); left=np.stack([-fwd[:,1],fwd[:,0]],1)
    yaw=np.unwrap(np.arctan2(fwd[:,1],fwd[:,0])); mv.append(np.stack([(d*fwd[:-1]).sum(1),(d*left[:-1]).sum(1),np.diff(yaw),np.diff(cam[:,2]),np.degrees(np.arccos(np.clip(R[1:,2,1],-1,1)))],1))
mv=np.concatenate(mv); print('motion per step: forward, left, turn(rad), height, tilt(deg); quantiles 0,1,50,99,100'); print(np.quantile(mv,[0,.01,.5,.99,1],axis=0).round(3))
rng=np.random.default_rng(0); res={9:[],15:[]}
for j in range(24):
    cam,R,dep=a[f'{j}_cam'],a[f'{j}_rot'].reshape(-1,3,3),a[f'{j}_depth'].reshape(-1,81)
    X=(cam[:,None]+np.einsum('tij,cj,tc->tci',R,ray,dep)).reshape(-1,3); sz=int(a[f'{j}_size'])
    for t in rng.integers(50,1001,12):
        n=(t-4)*81; x=(X[:n]-cam[t])@R[t]; w=-x[:,2]; s=np.maximum(w,1e-6); u=(C+F*x[:,0]/s)/7; v=(C-F*x[:,1]/s)/7; ok=(w>.05)&(u>=0)&(u<9)&(v>=0)&(v<9)
        d=dep[t]; c=np.floor(v[ok]).astype(int)*9+np.floor(u[ok]).astype(int); cand=np.bincount(c,minlength=81)
        hit=np.abs(np.log(w[ok]/d[c]))<.15; good=np.bincount(c[hit],minlength=81)
        front=np.full(81,1e9); np.minimum.at(front,c,w[ok]); right=np.abs(np.log(front/d))<.15
        half=np.maximum(.5,.5*dep.reshape(-1)[:n][ok]/w[ok]); gf=np.zeros(81,bool)
        for q in np.nonzero(good==0)[0]:
            r_,c_=divmod(q,9); gf[q]=((np.abs(u[ok]-c_-.5)<=half)&(np.abs(v[ok]-r_-.5)<=half)&(np.abs(np.log(w[ok]/d[q]))<.15)).any()
        k=d<99; h=k&(cand>0); res[sz].append((t,cand.mean(),cand.max(),(good>0)[k].mean(),((good>0)|gf)[k].mean(),right[h].mean(),good[h].sum()/max(cand[h].sum(),1),1-k.mean()))
for sz,r in res.items():
    r=np.array(r); print(f'maze {sz}: candidates per cell mean {r[:,1].mean():.0f}, max {r[:,2].max():.0f}; cells with a stored point of their surface: own cell {100*r[:,3].mean():.0f}%, with footprints {100*r[:,4].mean():.0f}%; frontmost is the right surface {100*r[:,5].mean():.0f}%; candidates on the right surface {100*r[:,6].mean():.0f}%; sky {100*r[:,7].mean():.0f}%')
    for lo,hi in ((50,250),(250,500),(500,1001)): q=(r[:,0]>=lo)&(r[:,0]<hi); print(f'   after {lo}-{hi} steps: {100*r[q,3].mean():.0f}% / {100*r[q,4].mean():.0f}%, candidates {r[q,1].mean():.0f}')
from PIL import Image
im=np.concatenate([np.concatenate([a[f'{j}_image'][t][...,:3],a[f'{j}_image'][t][...,3:].repeat(3,2)],0) for j,t in ((0,100),(0,400),(1,100),(1,300),(1,700),(2,500))],1); Image.fromarray(im).resize((im.shape[1]*4,im.shape[0]*4),0).save('/tmp/claude-1000/s/311812486044/scratchpad/mz/view.png')
