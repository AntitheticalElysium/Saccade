"""Read-only intervention on the dose of place evidence. Deposits stay intact."""
import inspect,sys
from .crossed import E,run
import numpy as np
import torch
from .route_audit import OFF

def split_sources(aligned,i,j,ts,outmask,rawpos,terrain,offset,eps):
    masks={k:np.zeros_like(outmask) for k in ('donor_right','donor_wrong','wrong_same','wrong_different')}
    if aligned is None:return masks
    lane,t_idx,dst,src,first=(x.cpu().numpy() for x in (aligned.lane,aligned.time,aligned.dst,aligned.src,aligned.first_time[aligned.group]))
    for row,(bi,ti,t) in enumerate(zip(i,j,ts)):
        ep=eps[bi];start=offset[ep.shard,ep.slot]
        idx=np.flatnonzero((lane==bi)&(t_idx==ti)&(dst<63)&(src<63))
        ids=idx[outmask[row,dst[idx]]];cells=dst[ids];old=first[ids];source=src[ids]
        correct=((rawpos[start+t].astype(int)+OFF[cells])==(rawpos[start+old].astype(int)+OFF[source])).all(1)
        common=terrain[start+t,cells]==terrain[start+old,source]
        for key,take in [('donor_right',correct),('donor_wrong',~correct),('wrong_same',~correct&common),('wrong_different',~correct&~common)]:
            masks[key][row,cells[take]]=True
    return masks

def factory():
    src=inspect.getsource(E.evaluate)
    find="fields=dict(episode=np.array([start+a for a in ii])"
    assert src.count(find)==1
    src=src.replace(find,"masks.update(split_sources(place.aligned,ii,jj,ts,masks['archive'],p,v,offset,games))\n                    "+find)
    key="for arm,reads in (('intact',place.reads),('empty',priors)):"
    assert src.count(key)==1
    src=src.replace(key,"""for arm,amount in [('intact',1),('half',.5),('quarter',.25),('empty',0)]:
                            reads=(place.reads if amount==1 else priors) if amount in (0,1) else {s:torch.lerp(priors[s].float(), r.float(), amount).to(r.dtype) for s,r in place.reads.items()}""")
    goal='gen=torch.Generator(device=dev).manual_seed(921590'
    assert src.count(goal)==1
    src=src.replace(goal,"""with torch.autocast('cuda',enabled=False):
                        power=torch.zeros(len(i),63,device=dev)
                        for layer in range(len(mem.gate)):
                            store=layer//mem.share
                            evidence=(place.reads[store][i,j,:63].float()-priors[store][i,j,:63].float())
                            power+=(mem.read_in[layer](evidence)*mem.gate[layer]).square().sum(-1)
                        for category,mask in masks.items():
                            fields['read_energy_'+category]=(power.cpu().numpy()*mask).sum(1)
                    """+goal)
    # Use the evaluator's live globals so the scoped patches in crossed.run take effect.
    E.__dict__['split_sources']=split_sources
    ns={};exec(compile(src,'<matched read intervention>','exec'),E.__dict__,ns)
    return ns['evaluate']
if __name__=='__main__':
    writer,weights,u=sys.argv[1:]
    run(writer,73034,weights,int(u),int(u),factory(),label='dose')
