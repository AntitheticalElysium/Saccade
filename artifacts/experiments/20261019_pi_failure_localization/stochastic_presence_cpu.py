"""One prespecified frame-level presence control, after failed local aggregation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
from fit_cpu import fit,predict
from score_cpu import discrimination
from stochastic_access_cpu import ratio_ci,CELLS
from torch.nn import functional as F

def pooled(x):return torch.cat([x[:,CELLS].float().mean(1),x[:,CELLS].float().std(1,unbiased=False)],-1)
def design(c,a,rep=None,future=None,prior=False):
    xs=[] if prior else [pooled(c)]
    if rep is not None:xs.extend([rep['belief'][:,CELLS].float().mean(1),rep['action_belief'].float()])
    if future is not None:xs.append(pooled(future))
    xs.append(F.one_hot(a.long(),17).float());return torch.cat(xs,-1).double()

def run():
    torch.set_num_threads(4);tape=load(OUTCOME/'train_tape.pt');allids=torch.where(tape['length']==15)[0];valid=np.load(BASE/'layouts_valid.npy')
    ids=allids[torch.from_numpy(valid[tape['row'][allids].numpy()].astype(bool))];split=np.asarray(tape['split'])[ids.numpy()];fm=torch.from_numpy(split=='FIT');am=torch.from_numpy(split=='AUDIT');wt=tape['weight'][ids].double()
    layout=np.load(BASE/'layouts.npy',mmap_mode='r');rr=tape['row'][ids].numpy();ss=tape['start'][ids].numpy()+15
    target=torch.from_numpy(np.array(layout[rr,ss,:,:3])).bool()[:,CELLS].any(1);labels=load(POOL/'labels.pt');act=labels['actions'][tape['row'][ids],tape['start'][ids]+14]
    current=torch.from_numpy(np.load(OUTCOME/'current.npy',mmap_mode='r')[ids.numpy(),:63].copy()).float();future=torch.from_numpy(np.load(OUTCOME/'successor.npy',mmap_mode='r')[ids.numpy(),:63].copy()).float()
    panel=load(BASE/'panel.pt');dc=panel['tokens'][:,15:31,:63].float().flatten(0,1);df=panel['tokens'][:,16:32,:63].float().flatten(0,1);da=panel['actions'][:,15:31].flatten()
    y=panel['layouts'][:,16:32,CELLS,:3].bool().any(2);cur=panel['layouts'][:,15:31,CELLS,:3].bool().any(2)
    src=pins([Path(__file__),HERE/'STOCHASTIC_PRESENCE_PROTOCOL.md',HERE/'fit_cpu.py',HERE/'score_cpu.py',HERE/'stochastic_access_cpu.py',
        OUTCOME/'train_tape.pt',OUTCOME/'current.npy',OUTCOME/'successor.npy',BASE/'layouts.npy',BASE/'layouts_valid.npy',POOL/'labels.pt',BASE/'panel.pt']);report={};raw={}
    for name in NAMES:
        p=OUT/f'map_features_{name}.pt';z=load(p);assert torch.equal(z['indices'],ids);src.update(pins([p]));pred={};heads={};audit={}
        for route in ('prior','anchor','belief','successor'):
            x=design(current,act,z['train'] if route=='belief' else None,future if route=='successor' else None,route=='prior')
            h=fit(x[fm],target[fm].double(),wt[fm]);heads[route]=h;pp=predict(h,x[am]).clamp(0,1);audit[route]=(((pp-target[am].double()).square()*wt[am,None]).sum(0)/wt[am].sum()).tolist()
            rep={k:v.flatten(0,1) for k,v in z['dev'].items()} if route=='belief' else None
            xx=design(dc,da,rep,df if route=='successor' else None,route=='prior');pred[route]=predict(h,xx).clamp(0,1).reshape(200,16,3)
        native={r:v[:,:,:,CELLS].any(3).double() for r,v in z['native_mob'].items()}
        pred.update({f'native_{r}':v.mean(1) for r,v in native.items()});report[name]=dict(audit_Brier=audit,routes={});raw[name]=pred
        for route,prediction in pred.items():
            correction=prediction*(1-prediction)/(z['native_mob']['bank'].shape[1]-1) if route.startswith('native_') and name!='D_parent_ref' else torch.zeros_like(prediction)
            report[name]['routes'][route]={}
            for j,kind in enumerate(('zombie','cow','skeleton')):
                row={}
                for sub,mask in (('all',torch.ones_like(y[...,j])),('current_type_absent',~cur[...,j])):
                    a=prediction[...,j];t=y[...,j];err=(a-t.double()).square()-correction[...,j];n=mask.sum(1)
                    rr=discrimination(a[mask][None],t[mask][None]);rr.update(episodes=int(mask.any(1).sum()),positive_episodes=int((t&mask).any(1).sum()),mean_probability=float(a[mask].mean()),
                        corrected_Brier=ratio_ci((err*mask).sum(1),n),Brier_minus_anchor=ratio_ci(((err-(pred['anchor'][...,j]-t.double()).square())*mask).sum(1),n))
                    row[sub]=rr
                report[name]['routes'][route][kind]=row
        save(OUT/f'presence_heads_{name}.pt',dict(complete=True,heads=heads,audit=audit,source_sha256=pins([p,Path(__file__),HERE/'STOCHASTIC_PRESENCE_PROTOCOL.md'])))
        print(json.dumps(dict(stage='presence_complete',name=name,zombie={q:r['zombie']['current_type_absent'] for q,r in report[name]['routes'].items()})),flush=True)
    write(OUT/'stochastic_presence.json',dict(complete=True,models=report,source_sha256=src));save(OUT/'stochastic_presence_rows.pt',dict(predictions=raw,truth=y,current=cur,source_sha256=src))
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
