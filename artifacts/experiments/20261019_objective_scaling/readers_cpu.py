"""Post hoc matched frozen linear localization. No GRU updates."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np
import torch
from study import HERE,SEEDS,CONDITIONS,Model,load,batch,write,sha,auc,state_sha


@torch.no_grad()
def extract(model,data,condition,n):
    model.eval();states=[]
    for start in range(0,n,256):
        ix=np.arange(start,min(start+256,n));x,_=batch(data,ix,condition)
        _,h=model.gru(x);states.append(h[0].numpy())
    return np.concatenate(states)


def fit_reader(fit,test,fy,ty,panel,flip,current):
    mu=fit.mean(0);sd=fit.std(0).clip(.01)
    x=torch.from_numpy(((fit-mu)/sd).astype(np.float32))
    xt=torch.from_numpy(((test-mu)/sd).astype(np.float32))
    y=torch.from_numpy(fy.astype(np.float32))
    torch.manual_seed(2026101946);head=torch.nn.Linear(32,3)
    torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
    optimizer=torch.optim.Adam(head.parameters(),lr=.03)
    for _ in range(500):
        logits=head(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)+.001*head.weight.square().sum()
        optimizer.zero_grad();loss.backward();optimizer.step()
    with torch.no_grad():p=torch.sigmoid(head(xt)).numpy()
    out={}
    for j,label in enumerate(('hidden_current','regime','observation_next')):
        out[label]=dict(accuracy=float(((p[:,j]>.5)==ty[:,j]).mean()),
            Brier=float(((p[:,j]-ty[:,j])**2).mean()),AUROC=auc(p[:,j],ty[:,j]))
    stay=np.where(current,p[:,2],1-p[:,2])
    out['observation_next']['event_AUROC']=auc(stay[panel],flip[panel])
    return out,p


def main():
    torch.set_num_threads(2);assert json.loads((HERE/'results.json').read_text())['complete']
    train=load('train');test=load('test');fa=np.load(HERE/'data/train_audit.npz');ta=np.load(HERE/'data/test_audit.npz')
    fy=np.stack((fa['state'][:8192,63],fa['regime'][:8192],train['observed'][:8192,64]),axis=1)
    ty=np.stack((ta['state'][:,63],ta['regime'],test['observed'][:,64]),axis=1)
    primary=np.load(HERE/'test_predictions.npz');panel=primary['panel'];flip=primary['flip'];current=test['observed'][:,63]
    result=dict(post_hoc=True,models={});arrays={}
    for seed in SEEDS:
        for condition in (*CONDITIONS,'random_static64'):
            torch.manual_seed(seed);model=Model()
            if condition!='random_static64':
                ck=torch.load(HERE/'runs'/f'{condition}_seed{seed}'/'step4000.pt',map_location='cpu',weights_only=False)
                model.load_state_dict(ck['model'])
            condition_input='static64' if condition=='random_static64' else condition
            digest=state_sha(model.state_dict())
            hfit=extract(model,train,condition_input,8192);htest=extract(model,test,condition_input,len(ty))
            row,p=fit_reader(hfit,htest,fy,ty,panel,flip,current)
            assert digest==state_sha(model.state_dict())
            name=f'{condition}_seed{seed}';result['models'][name]=row;arrays[name]=p
            print(json.dumps(dict(name=name,**row)),flush=True)
    result['source_sha256']={n:sha(HERE/n) for n in ('readers_cpu.py','READER_NOTE.md')}
    np.savez_compressed(HERE/'reader_predictions.npz',**arrays)
    write(HERE/'reader_results.json',result)


if __name__=='__main__':main()
