"""Archived-cell scores for direct unseen-pose reads and stored donor reads."""
import importlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

T = importlib.import_module('artifacts.experiments.20261128_memory_fit.t3_memory')
DEVICE = T.DEV
L = 32
NS = T.NS
width = int(sys.argv[1])
oracle = len(sys.argv)>2 and sys.argv[2]=="oracle"
w = 8
pose_w = T.code_frequencies()
episodes = T.HM.episodes()
ROW, COL = T.KR, T.KC
world = torch.arange(64, device=DEVICE)
ruler_r = world[:, None].expand(64,64)
ruler_c = world[None, :].expand(64,64)


@torch.no_grad()
def update(m, k, v):
    ph = m.P @ k.transpose(1,2)
    gain = ph / (1 + (k@ph))
    m.W2.add_((v - k @ m.W2.transpose(1,2)).transpose(1,2) @ gain.transpose(1,2))
    # PH times its own transpose preserves symmetry to roundoff.
    m.P.sub_((ph @ ph.transpose(1,2)) / (1 + k@ph))


@torch.no_grad()
def run():
    start=time.monotonic()
    total = torch.zeros(14, dtype=torch.long, device=DEVICE)
    for b in range(0,len(episodes),L):
        eps=episodes[b:b+L]
        n=len(eps)
        frames=max(len(x) for x,_ in eps)
        pos=torch.full((n,frames,2),-1000,dtype=torch.long)
        tiles=torch.zeros((n,frames,63),dtype=torch.long)
        real=torch.zeros((n,frames),dtype=torch.bool)
        for i,(xy,v) in enumerate(eps):
            pos[i,:len(xy)] = torch.as_tensor(xy)
            tiles[i,:len(xy)] = torch.as_tensor(v.reshape(len(v),-1).astype('int64'))
            real[i,:len(xy)] = True
        pos, tiles, real = pos.to(DEVICE),tiles.to(DEVICE),real.to(DEVICE)
        hard_pos = pos.clamp(0,63)
        key = T.key(pose_w,hard_pos[...,0],hard_pos[...,1])
        m = T.T3Memory(n,width,64,63*NS,torch.float32,True)
        phi = m.phi(key)
        r = hard_pos[...,0,None]+ROW
        c = hard_pos[...,1,None]+COL
        inside = (r>=0)&(c>=0)&(r<64)&(c<64)&real[...,None]
        archived_pose = torch.zeros((n,64,64), dtype=torch.bool, device=DEVICE)
        last = torch.full((n,64,64),-1,dtype=torch.long,device=DEVICE)
        block = last.clone()
        lane = torch.arange(n,device=DEVICE)[:,None]
        largest = 64
        for t in range(frames):
            e=t-w-1
            if e>=0:
                active=real[:,e]
                v=F.one_hot((tiles[:,e]-1).clamp(0,NS-1),NS).to(phi.dtype)
                v=(v*inside[:,e,:,None]).flatten(1)[:,None]
                update(m,phi[:,e:e+1]*active[:,None,None],v)
                l=active.nonzero().flatten()
                archived_pose[l,hard_pos[l,e,0],hard_pos[l,e,1]]=True
            rr, cc = r[:,t].clamp(0,63), c[:,t].clamp(0,63)
            prev,pb = last[lane,rr,cc],block[lane,rr,cc]
            arch = inside[:,t]&(prev>=0)&(t-prev>w)
            exact=archived_pose[lane[:,0],hard_pos[:,t,0],hard_pos[:,t,1]]
            there=arch&exact[:,None]
            unseen=arch&~exact[:,None]
            raw=m.read(phi[:,t:t+1]).reshape(n,63,NS).argmax(-1)+1
            if bool(unseen.any()):
                # Geometry supplies a known donor only for the diagnostic.
                selected=unseen.any(-1).nonzero().flatten()
                pos_now = hard_pos[selected,t]
                delr = (ruler_r[None]-pos_now[:,0,None,None]).abs()
                delc = (ruler_c[None]-pos_now[:,1,None,None]).abs()
                delta = torch.maximum(delr, delc).masked_fill(~archived_pose[selected], largest)
                dist, idx = delta.flatten(1).min(-1)
                if oracle:
                    need = torch.zeros(len(selected),4096,device=DEVICE)
                    addresses=rr[selected]*64+cc[selected]
                    need.scatter_add_(1,addresses,unseen[selected].float())
                    support=F.avg_pool2d(need.reshape(-1,1,64,64),(7,9),stride=1,
                                         padding=(3,4),divisor_override=1)[:,0]
                    cand=(128*support-delta).masked_fill(~archived_pose[selected],-torch.inf)
                    idx=cand.flatten(1).argmax(-1)
                drow,dcol=idx//64,idx%64
                shifted_r=r[selected,t]-drow[:,None]+3
                shifted_c=c[selected,t]-dcol[:,None]+4
                covered=unseen[selected]&(shifted_r>=0)&(shifted_r<7)&(shifted_c>=0)&(shifted_c<9)
                dphi=m.phi(T.key(pose_w,drow[:,None],dcol[:,None]))
                read=(dphi@m.W2[selected].transpose(1,2)).reshape(-1,63,NS).argmax(-1)+1
                x=shifted_r.clamp(0,6)*9+shifted_c.clamp(0,8)
                read=read.gather(1,x)
                total[7]+=covered.sum()
                total[8]+=(covered&(read==pb[selected])).sum()
                total[9]+=(covered&(raw[selected]==pb[selected])).sum()
                total[10]+=(dist[:,None]==1).logical_and(unseen[selected]).sum()
                total[11]+=((dist[:,None]==1)&unseen[selected]&(raw[selected]==pb[selected])).sum()
                total[12]+=(dist[:,None]>=3).logical_and(unseen[selected]).sum()
                total[13]+=((dist[:,None]>=3)&unseen[selected]&(raw[selected]==pb[selected])).sum()
            total[0]+=arch.sum()
            total[1]+=there.sum()
            total[2]+=(there&(raw==pb)).sum()
            total[3]+=unseen.sum()
            total[4]+=(unseen&(raw==pb)).sum()
            if t:
                total[5]+=(unseen&(tiles[:,t-1]==pb)).sum()
                total[6]+=(arch&(tiles[:,t-1]==pb)).sum()
            li,k=inside[:,t].nonzero(as_tuple=True)
            last[li,rr[li,k],cc[li,k]]=t
            block[li,rr[li,k],cc[li,k]]=tiles[li,t,k]
        print('batch',b//L,'elapsed',round(time.monotonic()-start,1),flush=True)
    labels = ("all","exact","exact_ok","unseen","unseen_direct_ok","unseen_previous_screen_ok","previous_screen_ok",
              "nearest_overlap","nearest_aligned_ok","direct_ok_on_nearest_overlap","unseen_distance_1",
              "unseen_distance_1_ok","unseen_distance_ge3","unseen_distance_ge3_ok")
    row=dict(width=width) | dict(zip(labels,[int(x) for x in total.tolist()]))
    (Path(__file__).parent/f'recall_{width}{"_oracle" if oracle else ""}.json').write_text(json.dumps(row,indent=2)+'\n')
    print(row,flush=True)

run()
