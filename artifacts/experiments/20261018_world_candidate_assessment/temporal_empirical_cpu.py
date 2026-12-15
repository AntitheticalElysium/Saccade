"""Exact energy scores for two finite forecasts with identical frame marginals."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from shared import HERE,OUT,ALL,CELLS,load,save,write,pins,ci
from score_cpu import shuffled

def empirical_energy(x,y):
    x=x.double();y=y.double();m=x.shape[1]
    return ((x-y[:,None]).norm(dim=-1).mean(1)-.5*torch.cdist(x,x).mean((1,2)))/(x.shape[-1]**.5)

def run():
    torch.set_num_threads(4);t=load(OUT/'targets.pt');target=t['mob'][:,1:,CELLS,:].double()
    masks=dict(all=torch.ones(200,dtype=torch.bool),bright=t['bright'],dark=~t['bright'],
        root_mob_present=t['mob'][:,0].any((-1,-2)),root_zombie_present=t['mob'][:,0,:,0].any(-1))
    rows={};raw={};inputs=[]
    for name in ALL:
        if name=='D_parent_ref':continue
        p=OUT/f'recursive_{name}.pt';inputs.append(p);z=load(p);rows[name]={};raw[name]={}
        for reader,mob in z['mob'].items():
            x=mob[:,:,:,CELLS,:].double();s=shuffled(x);assert torch.equal(x.sum(1),s.sum(1))
            a=empirical_energy(x.flatten(2),target.flatten(1));b=empirical_energy(s.flatten(2),target.flatten(1));raw[name][reader]=dict(native=a,shuffled=b,difference=b-a)
            rows[name][reader]={group:dict(native=ci(a,mask),shuffled=ci(b,mask),shuffled_minus_native=ci(b-a,mask)) for group,mask in masks.items()}
    sources=pins([HERE/'MATCHED_EXECUTION_AMENDMENT.md',HERE/'temporal_empirical_cpu.py',HERE/'score_cpu.py',OUT/'targets.pt',*inputs])
    save(OUT/'temporal_empirical_per_root.pt',dict(values=raw,source_sha256=sources))
    write(OUT/'temporal_empirical.json',dict(estimand='Exact energy score of uniform8-point empirical forecasts; full M-squared spread',
        frame_marginals_identical=True,positive_difference_favors_native=True,summary=rows,source_sha256=sources))
    print({name:{r:v['all']['shuffled_minus_native'] for r,v in readers.items()} for name,readers in rows.items()},flush=True)

if __name__=='__main__':run()
