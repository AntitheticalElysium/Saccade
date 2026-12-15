"""Fixed frozen secondary summaries; first run after all primary fits complete."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np
import torch
from study import HERE,SEEDS,Model,load,batch,sha,write


def main():
    torch.set_num_threads(2)
    assert json.loads((HERE/'results.json').read_text())['complete']
    data=load('test');changed={**data,'viewA':data['viewB']}
    rows={}
    for seed in SEEDS:
        for condition in ('base1','static16','static64','crossview64','signal_target64'):
            name=f'{condition}_seed{seed}';model=Model()
            ck=torch.load(HERE/'runs'/name/'step4000.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model']);model.eval()
            pred_a=[];pred_b=[]
            with torch.no_grad():
                for start in range(0,2048,256):
                    ix=np.arange(start,start+256)
                    a,_=batch(data,ix,condition);b,_=batch(changed,ix,condition)
                    pred_a.append(torch.sigmoid(model(a))[:,0].numpy())
                    pred_b.append(torch.sigmoid(model(b))[:,0].numpy())
            a=np.concatenate(pred_a);b=np.concatenate(pred_b)
            row=dict(valid_view_swap_probability_RMSE=float(np.sqrt(((a-b)**2).mean())),
                original_signal_probability_std=float(a.std()),swapped_signal_probability_std=float(b.std()))
            if condition in ('static64','crossview64','signal_target64'):
                ll=[]
                with torch.no_grad():
                    for start in range(0,len(data['observed']),256):
                        ix=np.arange(start,min(start+256,len(data['observed'])))
                        x,y=batch(data,ix,'static64')
                        z=model(x)
                        ll.append(torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none').numpy())
                row['common_sameview64_target_BCE']=float(np.concatenate(ll).mean())
            rows[name]=row
    write(HERE/'secondary_results.json',dict(models=rows,source_sha256={p:sha(HERE/p) for p in ('SCORING_NOTE.md','secondary_cpu.py')}))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
