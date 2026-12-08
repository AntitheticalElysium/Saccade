"""Separate pixel mean and likelihood scale under identical fixed looks."""
import argparse
import importlib
import json
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
A=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.analyse")
E,R,OUT=A.E,A.R,A.OUT
M,DEV=R.M,R.DEV


@torch.no_grad()
def capture(name,group):
    model,cfg,teacher=R.B.load()
    E.restore(model,name,A.T.UPDATES)
    eps,start,anchors,length=R.panel(cfg,group)
    original=A.read(name,group)
    columns=dict(mean=[],scale=[],pixels=[],visual=[])
    saved=R.log_crop
    for offset in range(0,len(eps),6):
        ids=np.arange(offset,min(offset+6,len(eps)))
        rows=[]

        def capture_crop(model,g,v,fix,truth):
            cells=M.window(fix)
            h=model.tsp.reconstruct(g[:,0],v[:,0],cells)
            mu,s=model.pixels(h,v[:,0],cells)
            rows.append((mu.float().cpu().numpy(),s.float().cpu().numpy(),truth.cpu().numpy()))
            return -M.pixel_nll(mu,s,truth).mean((-1,-2))

        R.log_crop=capture_crop
        try:
            out=R.run_batch(model,cfg,teacher,{},eps,ids,start[ids],anchors[ids],
                            length,("fixed_24",),None,False,None,True)
        finally:
            R.log_crop=saved
        ref=original["names"].tolist().index("fixed_24")
        np.testing.assert_array_equal(out["look"][:,:,0],original["look"][ids,:,ref])
        np.testing.assert_array_equal(out["query_windows"],original["query_windows"][ids])
        mask=np.isfinite(out["visual"][:,:,0,0])
        scored=np.flatnonzero(mask.any(0))
        assert len(scored)*2==len(rows)
        for k,value in enumerate(("mean","scale","pixels")):
            arr=np.stack([v[k] for v in rows])
            arr=arr.reshape(len(scored),2,*arr.shape[1:]).transpose(2,0,1,3,4)
            columns[value].append(arr[mask[:,scored]])
        columns["visual"].append(out["visual"][:,:,0][mask])
        print("capture",name,group,ids[-1]+1,len(eps),flush=True)
    return {k:np.concatenate(v) for k,v in columns.items()}


def per_site(x,mask,group):
    p=A.A.P(np.arange(len(mask)))
    dense=np.full((*mask.shape,x.shape[1]),np.nan,dtype=x.dtype)
    dense[mask]=x
    d={}
    for name,z in group.items():
        selected=np.zeros_like(mask)
        selected[mask]=z
        d[name]=A.A.summary(dense,selected[...,None],p)
    return d


@torch.no_grad()
def analyse_group(group,learned,center):
    pairs={}
    for i,x in enumerate((learned,center)):
        for j,y in enumerate((learned,center)):
            xs=[]
            triples=[torch.from_numpy(k) for k in (x["mean"],y["scale"],x["pixels"])]
            for mu,s,truth in zip(*(z.split(128) for z in triples)):
                xs.append(-M.pixel_nll(mu.to(DEV),s.to(DEV),truth.to(DEV)).mean((-1,-2)).cpu())
            pairs[i,j]=torch.cat(xs).numpy().astype(np.float64)
    np.testing.assert_array_equal(learned["pixels"],center["pixels"])
    np.testing.assert_allclose(pairs[0,0],learned["visual"],atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(pairs[1,1],center["visual"],atol=1e-5,rtol=1e-5)
    common=learned["pixels"].astype(np.float32)/127.5-1
    mean=.5*(pairs[0,0]-pairs[1,0]+pairs[0,1]-pairs[1,1])
    scale=.5*(pairs[0,0]-pairs[0,1]+pairs[1,0]-pairs[1,1])
    total=pairs[0,0]-pairs[1,1]
    np.testing.assert_allclose(mean+scale,total,atol=1e-7,rtol=1e-7)
    mse=((center["mean"]-common)**2-(learned["mean"]-common)**2).mean((-1,-2))

    ref=A.read("learned",group)
    base=A.read("center",group)
    i=ref["names"].tolist().index("fixed_24")
    mask=np.isfinite(ref["visual"][:,:,i,0])
    night=R.alignment(ref["sources"],ref["start"],mask.shape[1],"s_light")[mask]<.5
    cohorts={"all":np.ones(len(night),bool),"night":night,"day":~night}
    expected=ref["visual"][:,:,i][mask]-base["visual"][:,:,i][mask]
    return {k:per_site(v,mask,cohorts) for k,v in
            (("total",total),("mean_contribution",mean),("scale_contribution",scale),("mean_mse_gain",mse),
             ("repeat_delta",total-expected))}


def main(groups):
    torch.set_num_threads(2)
    result={}
    for group in groups:
        result[group]=analyse_group(group,capture("learned",group),capture("center",group))
        print(group,json.dumps(result[group]),flush=True)
        E.save_json(OUT/"pixel_attribution.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("groups",nargs="*",choices=("natural","event"))
    main(parser.parse_args(ARGS).groups or ("natural","event"))
