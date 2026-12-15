"""Allocate unused directions by minimizing the first causal correction in a new basis."""
import numpy as np
import torch

@torch.no_grad()
def select(book,prior_matrix,prior_mass,prior_map,old_uid,wi,qi,di,euid,uid,weights,vals,aligned,js,valid_js,metric=None):
    width=book.shape[-1];capacity=len(book)
    wids=wi.cpu().numpy();qids=qi.cpu().numpy();wu=euid.cpu().numpy();qu=uid.cpu().numpy()
    active=(weights>0).cpu().numpy();old=old_uid.cpu().numpy()
    old_maps=prior_map.to(torch.long).cpu().numpy();old_mass=prior_mass.cpu().numpy()
    donor=None if di is None else di.clone()
    wout=wids.copy();qout=qids.copy();snaps=[]
    bounds={} if aligned is None else {lane:(lo,hi) for lane,lo,hi in aligned.bounds}
    for lane in range(len(qi)):
        maps={};ats=None
        for u in np.unique(np.r_[wu[lane],qu[lane]]):
            cur=old_maps[lane].copy() if u==old[lane] else np.full(capacity,-1,dtype=np.int64)
            cur[:width]=np.arange(min(width,capacity))
            positions=np.where((wu[lane]==u)&active[lane])[0]
            need=positions[(wids[lane,positions]>=width)&(cur[wids[lane,positions]]<0)]
            if len(need):
                W=prior_matrix[lane].float().clone() if u==old[lane] else vals.new_zeros((width,vals.shape[-1]))
                totals=prior_mass[lane].clone() if u==old[lane] else torch.zeros_like(prior_mass[lane])
                last=max(need)
                for t in positions:
                    if t>last:break
                    i=int(wids[lane,t])
                    if cur[i]<0:
                        start=i//width*width;stop=min(start+width,capacity)
                        used=cur[start:stop];available=np.setdiff1d(np.arange(start,stop),used[used>=0])
                        ids=torch.as_tensor(available,device=W.device)
                        prediction=book[ids]@W
                        residual=prediction-vals[lane,t]
                        if metric is None:
                            energy=residual.square().sum(-1)
                        else:
                            cells=residual.unflatten(-1,(-1,metric.shape[-1]))
                            energy=((cells@metric)*cells).sum((-1,-2))
                        best=int(energy.argmin())
                        cur[i]=available[best]
                    g=book[cur[i]];weight=weights[lane,t]
                    totals[i]+=weight
                    residual=(vals[lane,t]-g@W)*(weight/totals[i].clamp_min(1e-12))
                    W.addr_(g,residual)
            # Unwritten queries are suppressed by zero evidence mass. Assign a
            # safe placeholder for those queries and for ineligible write rows.
            maps[u]=np.maximum(cur,0)
            wmask=wu[lane]==u;qmask=qu[lane]==u
            wout[lane,wmask]=maps[u][wids[lane,wmask]]
            qout[lane,qmask]=maps[u][qids[lane,qmask]]
            if u==(qu[lane,js] if bool(valid_js[lane]) else old[lane]):
                before=old_mass[lane]>0 if u==old[lane] else np.zeros(capacity,bool)
                before=before.copy();before[wids[lane,positions[positions+1<=js]]]=True
                ats=np.where(before,cur,-1)
        if ats is None:ats=old_maps[lane]
        snaps.append(ats)
        if lane in bounds:
            lo,hi=bounds[lane];times=aligned.g_time[lo:hi].cpu().numpy();ids=di[lo:hi].cpu().numpy()
            donor[lo:hi]=torch.as_tensor([maps[u][i] for u,i in zip(qu[lane,times],ids)],device=donor.device)
    tensor=lambda x:torch.as_tensor(x,device=qi.device,dtype=torch.long)
    return tensor(wout),tensor(qout),donor,tensor(np.stack(snaps))
