"""Fixed-budget CPU diagnostic of competing predictable and transient targets."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/'20261019_learned_delayed_prediction'
sys.path.insert(0,str(ORIGINAL))
from common import generate,posterior,oracle_forecasts,sha,state_sha

CONDITIONS=('base1','static16','static64','iid64','crossview64','signal_target64')
SEEDS=(11,29,47)


def write(path,x):Path(path).write_text(json.dumps(x,indent=2)+'\n')


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(64,32,batch_first=True)
        self.decoder=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,64))
    def forward(self,x):
        _,h=self.gru(x)
        return self.decoder(h[0])


def prepare():
    folder=HERE/'data';folder.mkdir(exist_ok=True);manifest={}
    for split,n,seed in [('train',131072,2026101941),('dev',8192,2026101942),('test',32768,2026101943)]:
        obs,state,regime=generate(n,seed)
        rng=np.random.default_rng(seed+100)
        a=rng.integers(2,size=(n,63),dtype=np.int8)
        b=rng.integers(2,size=(n,63),dtype=np.int8)
        np.savez(folder/f'{split}_observations.npz',observed=obs,viewA=a,viewB=b)
        np.savez_compressed(folder/f'{split}_audit.npz',state=state,regime=regime)
        np.save(folder/f'{split}_iid.npy',rng.integers(256,size=(n,72,8),dtype=np.uint8))
        manifest[split]=dict(episodes=n,seed=seed,sha256={f.name:sha(f) for f in folder.glob(f'{split}_*')})
    write(HERE/'data_manifest.json',manifest)
    print(json.dumps(manifest),flush=True)


def load(split):
    observations=np.load(HERE/f'data/{split}_observations.npz')
    return {**{k:observations[k] for k in observations.files},
            'iid':np.load(HERE/f'data/{split}_iid.npy',mmap_mode='r')}


def targets_count(condition):
    return 1 if condition in ('base1','signal_target64') else 16 if condition=='static16' else 64


def batch(data,ix,condition):
    obs=data['observed'][ix]
    x=np.zeros((len(ix),64,64),dtype=np.float32)
    y=np.zeros((len(ix),64),dtype=np.float32)
    x[:,:,0]=2*obs[:,:64]-1;y[:,0]=obs[:,64]
    if condition=='iid64':
        noise=np.unpackbits(data['iid'][ix,:65],axis=-1)[:,:,:63]
        x[:,:,1:]=2*noise[:,:64].astype(np.float32)-1
        y[:,1:]=noise[:,64]
    elif condition!='base1':
        dims=15 if condition=='static16' else 63
        x[:,:,1:dims+1]=2*data['viewA'][ix,None,:dims]-1
        y[:,1:dims+1]=data['viewB' if condition=='crossview64' else 'viewA'][ix,:dims]
    return torch.from_numpy(x),torch.from_numpy(y)


@torch.no_grad()
def predict(model,data,condition):
    model.eval();pred=[];target=[];D=targets_count(condition)
    for start in range(0,len(data['observed']),256):
        ix=np.arange(start,min(start+256,len(data['observed'])))
        x,y=batch(data,ix,condition)
        pred.append(torch.sigmoid(model(x)).numpy());target.append(y.numpy())
    model.train()
    return np.concatenate(pred),np.concatenate(target),D


def gradient_allocation(model,data,condition):
    D=targets_count(condition)
    parameters=tuple(model.gru.parameters());signal=[];nuisance=[]
    fixed=np.random.default_rng(2026101944).integers(len(data['observed']),size=(4,128))
    for ix in fixed:
        x,y=batch(data,ix,condition);logits=model(x)
        ls=F.binary_cross_entropy_with_logits(logits[:,0],y[:,0])
        gs=torch.autograd.grad(ls,parameters,retain_graph=D>1)
        signal.append(np.concatenate([g.detach().numpy().ravel() for g in gs]))
        if D>1:
            ln=F.binary_cross_entropy_with_logits(logits[:,1:D],y[:,1:D])
            gn=torch.autograd.grad(ln,parameters)
            nuisance.append(np.concatenate([g.detach().numpy().ravel() for g in gn]))
    s=np.mean(signal,axis=0).astype(float);sn=float(np.linalg.norm(s))
    row=dict(signal_unweighted_norm=sn,signal_actual_weight=1/D,
             signal_weighted_norm=sn/D,minibatches=4)
    if D>1:
        n=np.mean(nuisance,axis=0).astype(float);nnorm=float(np.linalg.norm(n));nw=(D-1)/D
        row.update(nuisance_unweighted_norm=nnorm,nuisance_actual_weight=nw,
            nuisance_weighted_norm=nnorm*nw,
            nuisance_to_signal_weighted_norm_ratio=float(nnorm*nw/(sn/D+1e-30)),
            cosine=float(s@n/(sn*nnorm+1e-30)))
    return row


def fit(seed,condition):
    torch.manual_seed(seed);model=Model().cpu()
    assert all(v.device.type=='cpu' for v in model.parameters())
    init=state_sha(model.state_dict());optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    train=load('train');dev=load('dev');rng=np.random.default_rng(100000+seed)
    pins={str(p.relative_to(HERE)):sha(p) for p in (HERE/'PROTOCOL.md',HERE/'EXACT_ARGUMENT.md',HERE/'study.py',HERE/'data_manifest.json')}
    pins['../20261019_learned_delayed_prediction/common.py']=sha(ORIGINAL/'common.py')
    run=HERE/'runs'/f'{condition}_seed{seed}';run.mkdir(parents=True,exist_ok=True)
    grad0=gradient_allocation(model,train,condition)
    write(run/'identity.json',dict(condition=condition,seed=seed,initial_sha256=init,source_sha256=pins,
        parameters=sum(p.numel() for p in model.parameters()),initial_gradient=grad0,device='cpu',threads=2))
    D=targets_count(condition);order=hashlib.sha256();losses=[];start=time.monotonic()
    with (run/'curve.jsonl').open('w') as log:
        for update in range(1,4001):
            ix=rng.integers(len(train['observed']),size=128);order.update(ix.tobytes())
            x,y=batch(train,ix,condition)
            logits=model(x);loss=F.binary_cross_entropy_with_logits(logits[:,:D],y[:,:D])
            optimizer.zero_grad(set_to_none=True);loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(loss) and torch.isfinite(gn)
            optimizer.step();losses.append(loss.item())
            if update%500==0:
                row=dict(update=update,train_BCE=float(np.mean(losses)),seconds=time.monotonic()-start)
                losses=[]
                if update in (500,1500,4000):
                    p,t,_=predict(model,dev,condition);p=np.clip(p,1e-8,1-1e-8)
                    row['dev_signal_Brier']=float(((p[:,0]-t[:,0])**2).mean())
                    row['dev_BCE']=float((-(t[:,:D]*np.log(p[:,:D])+(1-t[:,:D])*np.log1p(-p[:,:D]))).mean())
                log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps(dict(seed=seed,condition=condition,**row)),flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(),batch_rng=rng.bit_generator.state,
            update=4000,condition=condition,seed=seed,source_sha256=pins),run/'step4000.pt')
    write(run/'complete.json',dict(condition=condition,seed=seed,update=4000,
        checkpoint_sha256=sha(run/'step4000.pt'),final_model_sha256=state_sha(model.state_dict()),
        batch_order_sha256=order.hexdigest(),seconds=time.monotonic()-start,
        final_gradient=gradient_allocation(model,train,condition),source_sha256=pins))


def auc(score,label):
    label=np.asarray(label,dtype=bool);_,inv,count=np.unique(score,return_inverse=True,return_counts=True)
    ranks=np.cumsum(count)-(count-1)/2;n=label.sum();m=len(label)-n
    return float((ranks[inv][label].sum()-n*(n+1)/2)/(n*m))


def interval(a):
    rng=np.random.default_rng(2026101945);v=[]
    for _ in range(100):
        ix=rng.integers(len(a),size=(20,len(a)));v.extend(a[ix].mean(1).tolist())
    return dict(mean=float(a.mean()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),
        scope='2000 episode bootstraps conditional on three fixed fits; not seed-population CI')


def evaluate():
    assert all((HERE/'runs'/f'{c}_seed{s}'/'complete.json').exists() for c in CONDITIONS for s in SEEDS)
    data=load('test');audit=np.load(HERE/'data/test_audit.npz');x=data['observed'];states=audit['state']
    posterior64=posterior(x[:,:64]);oracle=oracle_forecasts(posterior64)[:,0]
    from common import ALPHA
    hidden_p=.5+.5*((posterior64[...,1]-posterior64[...,0])*(1-2*ALPHA)[None]).sum(1)
    shock=(x[:,60]==x[:,61])&(x[:,61]==x[:,62])&(x[:,63]!=x[:,62])
    panel=shock&(x[:,62]==states[:,62])
    flip=(states[:,63]!=states[:,62])&(x[:,63]==states[:,63])
    report=dict(complete=False,test_episodes=len(x),models={},contrasts={},
        panel=dict(episodes=int(panel.sum()),flips=int((panel&flip).sum()),outliers=int((panel&~flip).sum())),
        oracle_signal_Brier=float(((oracle-x[:,64])**2).mean()),
        oracle_hidden_decision_accuracy=float(((hidden_p>.5)==states[:,64]).mean()),
        oracle_forecast_event_AUROC=auc(np.where(x[:,63],oracle,1-oracle)[panel],flip[panel]))
    arrays=dict(target=x[:,64],oracle=oracle,panel=panel,flip=flip,hidden_next=states[:,64]);identities=[]
    for seed in SEEDS:
        for condition in CONDITIONS:
            name=f'{condition}_seed{seed}';run=HERE/'runs'/name
            identity=json.loads((run/'identity.json').read_text());complete=json.loads((run/'complete.json').read_text())
            for relative,digest in identity['source_sha256'].items():assert sha(HERE/relative)==digest
            assert sha(run/'step4000.pt')==complete['checkpoint_sha256']
            model=Model();ck=torch.load(run/'step4000.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'])
            p,y,D=predict(model,data,condition);p=p.astype(float).clip(1e-8,1-1e-8)
            ll=-(y*np.log(p)+(1-y)*np.log1p(-p));bb=(p-y)**2
            row=dict(signal_Brier=float(bb[:,0].mean()),signal_BCE=float(ll[:,0].mean()),
                probability_MSE_vs_oracle=float(((p[:,0]-oracle)**2).mean()),
                aggregate_BCE=float(ll[:,:D].mean()),aggregate_Brier=float(bb[:,:D].mean()),
                nuisance_BCE=float(ll[:,1:D].mean()) if D>1 else None,
                nuisance_Brier=float(bb[:,1:D].mean()) if D>1 else None,
                event_AUROC=auc(np.where(x[:,63],p[:,0],1-p[:,0])[panel],flip[panel]),
                hidden_next_decision_accuracy=float(((p[:,0]>.5)==states[:,64]).mean()),
                weights_unchanged=state_sha(model.state_dict())==complete['final_model_sha256'])
            assert row['weights_unchanged']
            report['models'][name]=row;arrays[name]=p[:,0]
            identities.append(dict(seed=seed,condition=condition,initial=identity['initial_sha256'],order=complete['batch_order_sha256']))
            print(json.dumps(dict(name=name,**row)),flush=True)
    for seed in SEEDS:
        rows=[r for r in identities if r['seed']==seed]
        for field in ('initial','order'):assert len({r[field] for r in rows})==1
    for lhs,rhs in [('static16','base1'),('static64','base1'),('iid64','base1'),
                    ('crossview64','static64'),('signal_target64','static64'),('signal_target64','base1')]:
        perseed=np.stack([(arrays[f'{lhs}_seed{s}']-x[:,64])**2-(arrays[f'{rhs}_seed{s}']-x[:,64])**2 for s in SEEDS])
        report['contrasts'][lhs+'_minus_'+rhs]=dict(signal_Brier=interval(perseed.mean(0)),seed_means=perseed.mean(1).tolist())
    report['identities']=identities;report['complete']=True
    np.savez_compressed(HERE/'test_predictions.npz',**arrays)
    report['source_sha256']={n:sha(HERE/n) for n in ('PROTOCOL.md','EXACT_ARGUMENT.md','study.py','data_manifest.json','test_predictions.npz')}
    write(HERE/'results.json',report)
    print(json.dumps({'complete':True,'contrasts':report['contrasts']}),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','evaluate']);p.add_argument('--seed',type=int)
    args=p.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='train':
        for condition in CONDITIONS:fit(args.seed,condition)
    else:evaluate()
