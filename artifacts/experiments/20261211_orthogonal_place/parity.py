"""Regression checks of the deployed constructor against the pinned pre-change implementation."""
from importlib import import_module
import json
from pathlib import Path
import torch
from saccade import model as M
from unittest.mock import patch

previous=import_module("artifacts.experiments.20261211_linear_capacity.stream")
OUT=Path(__file__).parent/'run'


@torch.no_grad()
def check_prior(mem):
    dev=torch.device('cuda')
    original=[s.W2_0.clone() for s in mem.stores]
    p,w=previous.fixtures(mem,2,96,"ordinary")
    a,b=previous.LegacyStream(mem,2,dev),M.PlaceStream(mem,2,dev)
    fix=torch.full((2,1,2),4,device=dev);u=torch.tensor([[2],[3]],device=dev)
    max_rel=0.
    for t in range(96):
        if t in (24,53):
            for s in mem.stores:s.W2_0.add_(.001)
        uid=u+(torch.tensor([[0],[10]],device=dev) if t>=48 else 0)
        for stream in (a,b):
            xy=p[:,t:t+1];ts=torch.full_like(uid,t)
            with torch.autocast('cuda',torch.bfloat16,enabled=(t%2==0)):stream.read(xy,ts,uid,fix)
            stream.pending.append(([(k[:,t:t+1],v[:,t:t+1],wt[:,t:t+1]) for k,v,wt in w],uid))
            stream.seen=torch.cat((stream.seen,torch.cat((uid[...,None],ts[...,None],xy),-1)),1)
        x=torch.stack(a.values).float();y=torch.stack(b.values).float()
        max_rel=max(max_rel,float((x-y).norm()/x.norm().clamp_min(1e-12)))
    for s,old in zip(mem.stores,original):s.W2_0.copy_(old)
    assert max_rel<2e-4,max_rel
    return max_rel


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    _,world=previous.load_world()
    m=world.denoiser.place
    out={"prior_change_reset_mixed_autocast_max_relative":check_prior(m)}
    with patch.object(previous,'RankOneStream',M.PlaceStream):
        for name,n,length in [('ordinary',1,128),('ordinary',8,192),('stress',1,1024)]:
            r=previous.replay(m,n,length,name,torch.device("cuda"),runs=2)
            assert r['checks']['read']['rel']<1e-5 and r['checks']['P']['rel']<1e-6 and r['fork_isolated'],r
            out[f"{name}_{n}"]=r
            (OUT/'integrated_parity.json').write_text(json.dumps(out,indent=2)+'\n')
            print(name,n,r['checks'],flush=True)


if __name__=='__main__':main()
