"""Score the jointly executed local/recursive arms, with correct observed anchors."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,torch
from shared import HERE,OUT,CORE,load,save,write,pins
from score_cpu import raw_metrics,summaries,brier

def local_metrics(z,t):
    v=raw_metrics(z,t,'teacher');h=z['hud'][...,0].double();M=h.shape[1]
    prev=t['hud'][:,:-1,0].double();truth=t['hud'][:,1:,0].double();decoded=t['decoded_real']['hud'][:,:-1,0].double()
    label=truth<=prev-.5;drop=h<=prev[:,None]-.5;alt=h<=decoded[:,None]-.5
    v['health_drop_pred_rate']=drop.double().mean((1,2));v['health_drop_pred_amount']=(prev[:,None]-h).clamp_min(0).mean((1,2))
    for H in (1,4,8,16):
        for name,event in [('health_drop',drop),('health_drop_decoded_root',alt)]:
            p=event[:,:,:H].any(-1).double().mean(1);y=label[:,:H].any(-1)
            bs,ub=brier(p,y,M);v[f'{name}_Brier_H{H}']=bs;v[f'{name}_unbiased_Brier_H{H}']=ub
            v[f'{name}_predicted_P_H{H}']=p;v[f'{name}_true_P_H{H}']=y.double()
    return v

def run():
    torch.set_num_threads(4);t=load(OUT/'targets.pt');p=load(OUT/'score_per_root.pt')
    masks=p['masks'];raw={};meta={};paths=[OUT/'targets.pt',OUT/'score_per_root.pt']
    # Both exact-state controls and same-reader controls remain separately named.
    fixed=dict(mob={r:m[:,0,None,None].expand(-1,1,16,-1,-1) for r,m in t['decoded_real']['mob'].items()},
        hud=t['decoded_real']['hud'][:,0,None,None].expand(-1,1,16,-1))
    raw['observed_decoded_root_copy']=raw_metrics(fixed,t,'recursive')
    local=dict(mob={r:m[:,:-1,None].transpose(1,2) for r,m in t['decoded_real']['mob'].items()},
        hud=t['decoded_real']['hud'][:,:-1,None].transpose(1,2))
    raw['observed_decoded_local_copy']=local_metrics(local,t)
    for name in CORE:
        path=OUT/f'matched_{name}.pt'
        if not path.exists():continue
        z=load(path);paths.append(path);meta[name]={k:v for k,v in z.items() if k!='arms'}
        raw[f'teacher/{name}']=local_metrics(z['arms']['teacher'],t)
        raw[f'recursive/{name}']=raw_metrics(z['arms']['recursive'],t,'recursive')
    summary={name:{group:summaries(values,mask) for group,mask in masks.items()} for name,values in raw.items()}
    contrasts={}
    for name in CORE:
        a=f'recursive/{name}';b=f'teacher/{name}'
        if a not in raw:continue
        comparisons=[(a,b,raw[a],raw[b]),(a+' current',a+' historical',raw[a],p['values'][a]),
            (a,'observed_decoded_root_copy',raw[a],raw['observed_decoded_root_copy']),
            (b,'observed_decoded_local_copy',raw[b],raw['observed_decoded_local_copy'])]
        for an,bn,av,bv in comparisons:
            differences={key:av[key]-bv[key] for key in sorted(av.keys()&bv.keys())}
            contrasts[an+' minus '+bn]={group:summaries(differences,mask) for group,mask in masks.items()}
    sources=pins([HERE/'MATCHED_EXECUTION_AMENDMENT.md',HERE/'score_matched_cpu.py',HERE/'score_cpu.py',HERE/'shared.py',*paths])
    save(OUT/'matched_per_root.pt',dict(values=raw,masks=masks,source_sha256=sources))
    write(OUT/'matched_scores.json',dict(complete=len(meta)==len(CORE),models=list(meta),summary=summary,paired_comparisons=contrasts,world_metadata=meta,source_sha256=sources,
        teacher_event_anchor='actual observed previous health at every step; decoded-observed sensitivity reported separately',
        teacher_information='Each teacher step receives its own real15-frame history; it is not an H16 forecast from the original root.'))
    for name in summary:
        row=summary[name]['all'];print(json.dumps(dict(arm=name,mob_frame_ES=row['real_mob_frame_ES_mean'],
            health_MAE=row['health_mean_path_MAE'],health_drop_rate=row['health_drop_pred_rate'])),flush=True)

if __name__=='__main__':run()
