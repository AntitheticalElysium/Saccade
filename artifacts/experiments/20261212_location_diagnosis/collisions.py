"""Count merged and split addresses, and check what a stricter geometric score could reject."""
import json
import numpy as np
import torch
from .crossed import E,OUT,PARENT,router_with_time
from .route_audit import panels,OFF
from saccade import train as T,data as D,model as M

@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();w=M.M0(cfg);T.set_location(w,cfg);mem=w.denoiser.place;route=router_with_time()
    plan=json.load(open(PARENT/'panels.json'))['panels']['replicate']['items'];lookup={e.key:e for e in D.load_split(cfg)['monitor']}
    pos,terrain,offset=panels.raw_labels('monitor');result=[]
    for arm in ('clean','drift'):
        for item in plan:
            e=lookup[item['key']];L=item['length'];start=offset[e.shard,e.slot];actual=pos[start:start+L].astype(int);relative=actual-actual[0]
            estimated=E.distorted(actual,e.key) if arm=='drift' else relative
            _,real=np.unique(relative,axis=0,return_inverse=True);_,guessed=np.unique(estimated,axis=0,return_inverse=True)
            tbl=np.zeros((real.max()+1,guessed.max()+1),int);np.add.at(tbl,(real,guessed),1);found=tbl>0
            facts=panels.facts(actual,terrain[start:start+L]);ix=np.arange(L-249,L,16);pt=torch.from_numpy(estimated)
            times=torch.from_numpy(ix)[None];uid=torch.ones_like(times);seen=torch.cat([torch.ones(L,1,dtype=torch.long),torch.arange(L)[:,None],pt],1)[None]
            _,a=route(mem,seen,uid,times,pt[ix][None],torch.ones_like(uid,dtype=torch.bool));checks=[]
            if a is not None:
                t=ix[a.time.numpy()];dst=a.dst.numpy();src=a.src.numpy();old=a.first_time[a.group].numpy()
                ids=np.flatnonzero((dst<63)&(src<63));ids=ids[facts['archive'][t[ids],dst[ids]]]
                for j,k,dk,sk in zip(t[ids],old[ids],dst[ids],src[ids]):
                    matches=np.flatnonzero(guessed[:j-mem.window]==guessed[k])
                    hit=(actual[matches]+OFF[sk]==actual[j]+OFF[dk]).all(1)
                    loc=mem.location
                    # Keep a high-precision recomputation as explanatory score; fp32 GEMM picks the donor.
                    score=(loc.phase(pt[j])+loc.psi[dk]-loc.phase(pt[k])-loc.psi[sk]).cos().mean().item()
                    checks.append([score,int(hit[0]),int(hit[-1]),float(hit.mean())])
            result.append(dict(mode=arm,episode=e.key,poses=int(tbl.shape[0]),tags=int(tbl.shape[1]),frames=L,
                merged=int((found.sum(0)>1).sum()),split=int((found.sum(1)>1).sum()),
                frames_in_merged=int(tbl[:,found.sum(0)>1].sum()),eligible=int(facts['archive'][ix].sum()),checks=checks))
    (OUT/'collisions.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
