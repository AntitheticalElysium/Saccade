import argparse
import importlib
import json
from pathlib import Path
import torch

B=importlib.import_module('artifacts.experiments.20261128_hash_stateful.benchmark')
M=B.M
H=importlib.import_module('artifacts.experiments.20261128_hash_stateful.hard_probe')

def test(lanes,steps,carried):
    args,_=B.fixture(lanes,steps,2,M.DIM,98,torch.float32,True)
    base,readout,_,_,queries,gate=args
    del args
    torch.manual_seed(13060)
    candidates = torch.randn(steps,lanes,63,98,device=B.DEV)
    with torch.no_grad():
        if carried:
            # Prefix with distinct earlier observations at related poses.
            # The following comparison starts from the same nonempty state.
            q_prior=queries[:, :24].flip(1)
            v_prior=torch.randn(24,lanes,63,98,device=B.DEV)
            _,_,base,readout,_=H.select_from_memory(base,readout,q_prior,v_prior,gate,True)
        ids=H.select_from_memory(base,readout,queries,candidates,gate,False)
        h=queries.transpose(0,1).gather(2,ids[...,None].expand(-1,-1,-1,M.DIM))
        y=candidates.gather(2,ids[...,None].expand(-1,-1,-1,98))
    del candidates
    assert int(h.count_nonzero(-1).max())<=32
    pack=M.pack(h,32)
    def run(mode,dtype):
        g=torch.nn.Linear(196,1,device=B.DEV,dtype=dtype)
        g.load_state_dict(gate.state_dict())
        v=y.to(dtype).detach().requires_grad_()
        args=(base.to(dtype),readout.to(dtype),h.to(dtype),v,queries.to(dtype),g)
        if mode=='reference':
            out=B.reference(*args,(pack[0].to(dtype),pack[1]))
        else:
            out=B.compact(*args,'mixed',16)
        grads=torch.autograd.grad(out[0].square().mean(),(*g.parameters(),v))
        return tuple(x.detach().float() for x in (*out,*grads))

    gold=run('reference',torch.float64)
    ans={}
    names=('read','weights','covariance','readout','gate_grad','gate_bias_grad','payload_grad')
    for mode in ('reference','compact'):
        out=run(mode,torch.float32)
        ans[mode]={k:float((x-y).norm()/x.norm().clamp_min(1e-15))
                   for k,x,y in zip(names,gold,out)}
        del out
    return dict(lanes=lanes,steps=steps,relative_error_vs_fp64=ans)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--carried",action="store_true")
    parser.add_argument("--fused-pair",action="store_true")
    parser.add_argument("--sparse-projection",action="store_true")
    opts=parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if opts.fused_pair:
        B.enable_fused_pair()
    if opts.sparse_projection:
        B.enable_sparse_projection()
    rows=[]
    for lanes,steps in ((8,64),(2,256)):
        row=test(lanes,steps,opts.carried)
        print(row,flush=True)
        rows.append(row)
        torch.cuda.empty_cache()
    label="carried" if opts.carried else "cold"
    if opts.sparse_projection:
        label += "_sparse"
    Path(__file__).with_name(f"precision_{label}.json").write_text(json.dumps(rows,indent=2)+"\n")
