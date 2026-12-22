"""Rover, instructor's out-and-back drives (Codex's 20261222_rover_decision/drive.npz, true states; read only).
A. The return leg: how much of the view shows surfaces already seen on the way out, how long ago, from what angle.
B. How large an error in the believed pose the memory's address can take: a stored view (cell ray + depth) is projected
   into the current view with a pose error; is it still in the right cell of the 9 x 9 view, or next to it?"""
import sys, json, numpy as np
R='/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261222_rover_decision'
sys.path.insert(0,R); sys.dont_write_bytecode=True
import mujoco as mj
from drive import scene, TEST
from geometry import rays, camera as low
UP,PITCH=float(sys.argv[1]),np.deg2rad(float(sys.argv[2]))
def camera(m,d,q):                                                  # the same camera raised and tilted down
    o,Q=low(m,d,q); c,s=np.cos(PITCH),np.sin(PITCH)
    return o+np.array([0,0,UP]), Q@np.array([[1,0,0],[0,c,s],[0,-s,c]])
data=np.load(R+'/drive.npz'); rng=np.random.default_rng(0)
FOV=110.; f=4.5/np.tan(np.deg2rad(FOV/2)); x,y=np.meshgrid(np.arange(9)-4,4-np.arange(9))
V=np.stack([x.ravel(),y.ravel(),np.full(81,-f)],1); V/=np.linalg.norm(V,axis=1,keepdims=True)
cell=np.stack([x.ravel(),y.ravel()],1)
proj=lambda v:f*v[:,:2]/-v[:,2:]
def yaw(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
errs=[(0,0),(.05,1),(.1,2),(.2,3),(.3,5),(.5,10),(1.,20)]
seen=[];B={e:[0,0,0] for e in errs}; ages=[];angs=[];perframe=[]
for seed in list(TEST)[:24]:
    m=scene.build(seed)[0]; d=mj.MjData(m); q=data[f'{seed}_q']; pad=m.geom('pad').pos[:2]
    pos=q[:,:2]; turn=int(np.argmin(np.linalg.norm(pos-pad,axis=1)))
    cams=[camera(m,d,z) for z in q]
    # static surfaces only; the state's own rover geoms are excluded by the ray's body test
    for t in range(turn+15,len(q),4):
        o,Q=camera(m,d,q[t]); r=V@Q.T; g,z=rays(m,d,o,r); ok=(z>.3)&(z<25)&(m.geom_bodyid[np.maximum(g,0)]==0)&(g>=0)
        if not ok.any(): continue
        P=o+r*z[:,None]; first=np.full(81,-1); 
        for s in range(turn,-1,-3):                                   # newest outbound view first
            b,W=cams[s]; u=(P-b)@W; ij=proj(u); vis=ok&(first<0)&(u[:,2]<-.04)&(np.abs(ij)<4.5).all(1)
            if not vis.any(): continue
            mj.mj_forward(m,d); D=P[vis]-b; n=np.linalg.norm(D,axis=1); d.qpos[:]=q[s]; mj.mj_forward(m,d)
            _,dep=rays(m,d,b,D/n[:,None]); k=np.flatnonzero(vis)[np.abs(dep-n)<.05*np.maximum(n,1)]
            if not len(k): continue
            first[k]=s; ages+= [(t-s)/10]*len(k)
            a=(P[k]-b)/np.linalg.norm(P[k]-b,axis=1,keepdims=True); c=(P[k]-o)/np.linalg.norm(P[k]-o,axis=1,keepdims=True)
            flat=lambda w:w[:,:2]/np.linalg.norm(w[:,:2],axis=1,keepdims=True)
            angs+=np.degrees(np.arccos(np.clip((flat(a)*flat(c)).sum(1),-1,1))).tolist()
            # B: the outbound view stores its own cell ray and depth to P; read now with a wrong relative pose
            for e in errs:
                off=np.r_[rng.normal(0,e[0]/np.sqrt(2),2),0]; Y=yaw(np.deg2rad(rng.normal(0,e[1])))
                believed=(P[k]-o)@Y.T+off; w=believed@Q; got=np.rint(proj(w)); want=cell[k]
                h=(np.abs(got-want).max(1)); h[w[:,2]>=-.04]=99
                B[e][0]+=len(k); B[e][1]+=int((h==0).sum()); B[e][2]+=int((h<=1).sum())
        d.qpos[:]=q[t]
        perframe.append(((first>=0).sum(),ok.sum()))
pf=np.array(perframe); ages=np.array(ages); angs=np.array(angs)
print(f'camera {UP:.1f} m higher, {np.rad2deg(PITCH):.0f} deg down |','return-leg frames',len(pf),'| ground/rock cells per frame',pf[:,1].mean().round(1),'| already seen on the way out: %.1f%%'%(100*pf[:,0].sum()/pf[:,1].sum()))
print('seconds since that view, median and 90%:',np.percentile(ages,[50,90]).round(1),'| viewing angle change (horizontal), quartiles:',np.percentile(angs,[25,50,75]).round(0))
print('share seen from within 45 deg: %.1f%%, beyond 120 deg: %.1f%%'%(100*(angs<45).mean(),100*(angs>120).mean()))
for e,(n,a,b) in B.items(): print(f'pose error {e[0]*100:.0f} cm, {e[1]} deg: right cell {100*a/n:.0f}%, right or next cell {100*b/n:.0f}%  (n {n})')
