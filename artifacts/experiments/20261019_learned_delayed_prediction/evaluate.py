"""Fixed episode-held-out evaluation. Label/oracle access is confined here."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import datetime
import json
import numpy as np
import torch
from common import (HERE, ARMS, SEEDS, LAGS, Predictor, posterior, oracle_forecasts,
                    oracle_joint_logloss, sha, json_write, state_sha, checks)


def auc(score, labels):
    labels=np.asarray(labels,dtype=bool)
    if labels.sum()==0 or labels.sum()==len(labels): return None
    _, inv, counts=np.unique(score,return_inverse=True,return_counts=True)
    ranks=np.cumsum(counts)-(counts-1)/2
    n=labels.sum();m=len(labels)-n
    return float((ranks[inv][labels].sum()-n*(n+1)/2)/(n*m))


def losses(p,y):
    p=np.clip(p,1e-9,1-1e-9)
    return dict(Brier=(p-y)**2,BCE=-(y*np.log(p)+(1-y)*np.log1p(-p)))


def interval(a,seed=2026101924):
    a=np.asarray(a);rng=np.random.default_rng(seed);values=[]
    for _ in range(100):
        ix=rng.integers(len(a),size=(20,len(a)))
        values.extend(a[ix].mean(1).tolist())
    return dict(mean=float(a.mean()),low=float(np.quantile(values,.025)),
                high=float(np.quantile(values,.975)),episode_bootstraps=2000)


@torch.no_grad()
def infer(model,obs,arm,joint=False):
    hs=[];preds=[];joint_losses=[]
    model.eval()
    for start in range(0,len(obs),512):
        chunk=obs[start:start+512]
        x=chunk[:,63:64] if arm=='multi1' else chunk[:,:64]
        h=model.encode(torch.from_numpy((2*x-1).astype(np.float32))[...,None])
        hs.append(h.numpy());pp=np.full((len(chunk),4),np.nan)
        for j in range(4):
            if arm=='next64' and j: continue
            q=torch.full((len(chunk),),j,dtype=torch.long)
            pp[:,j]=torch.sigmoid(model.decode(h,q)).numpy()
        preds.append(pp)
        if joint:
            ll=[]
            for t in range(64,72):
                logits=model.decode(h,torch.zeros(len(chunk),dtype=torch.long))
                target=torch.from_numpy(chunk[:,t].astype(np.float32))
                ll.append(torch.nn.functional.binary_cross_entropy_with_logits(
                    logits,target,reduction='none').numpy())
                nextx=torch.from_numpy((2*chunk[:,t:t+1]-1).astype(np.float32))[...,None]
                h=model.encode(nextx,None if arm=='multi1' else h[None])
            joint_losses.append(np.stack(ll,axis=1))
    return np.concatenate(hs),np.concatenate(preds),(np.concatenate(joint_losses) if joint else None)


def probe(fit_x,test_x,fit_y,test_y):
    """Labels used only to fit these frozen diagnostic readers, never the GRU."""
    torch.manual_seed(2026101925)
    mean=fit_x.mean(0);std=fit_x.std(0).clip(.01)
    x=torch.from_numpy(((fit_x-mean)/std).astype(np.float32))
    xt=torch.from_numpy(((test_x-mean)/std).astype(np.float32))
    y=torch.from_numpy(fit_y.astype(np.float32))
    decoder=torch.nn.Linear(x.shape[1],2)
    torch.nn.init.zeros_(decoder.weight);torch.nn.init.zeros_(decoder.bias)
    opt=torch.optim.Adam(decoder.parameters(),lr=.03)
    for _ in range(500):
        logits=decoder(x)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)+.001*decoder.weight.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): p=torch.sigmoid(decoder(xt)).numpy()
    return {target:dict(accuracy=float(((p[:,j]>.5)==test_y[:,j]).mean()),
        AUROC=auc(p[:,j],test_y[:,j]),Brier=float(((p[:,j]-test_y[:,j])**2).mean()))
        for j,target in enumerate(('hidden_state','regime'))},p


def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    # Test is first loaded only once every preregistered final checkpoint exists.
    assert all((HERE/'runs'/f'{a}_seed{s}'/'complete.json').exists() for s in SEEDS for a in ARMS)
    manifest=json.loads((HERE/'data_manifest.json').read_text())
    for split,entry in manifest['splits'].items():
        assert sha(HERE/f'data/{split}_observed.npy')==entry['observed_sha256']
        assert sha(HERE/f'data/{split}_audit.npz')==entry['audit_sha256']
    test=np.load(HERE/'data/test_observed.npy')
    truth=np.load(HERE/'data/test_audit.npz')
    state,regime=truth['state'],truth['regime']
    fit=np.load(HERE/'data/train_observed.npy')[:8192]
    ftruth=np.load(HERE/'data/train_audit.npz')
    fit_y=np.stack((ftruth['state'][:8192,63],ftruth['regime'][:8192]),axis=1)
    test_y=np.stack((state[:,63],regime),axis=1)
    target=test[:,63+LAGS]
    oracle=oracle_forecasts(posterior(test[:,:64]))
    oracle1=oracle_forecasts(posterior(test[:,63:64]))
    oracle_joint=oracle_joint_logloss(test)
    shock=(test[:,60]==test[:,61])&(test[:,61]==test[:,62])&(test[:,63]!=test[:,62])
    clean_before=test[:,62]==state[:,62]
    flip=(state[:,63]!=state[:,62])&(test[:,63]==state[:,63])
    noise=(state[:,63]==state[:,62])&(test[:,63]!=state[:,63])
    panel=shock&clean_before&(flip|noise)
    assert np.all(flip[panel]^noise[panel])
    out=dict(complete=False,checks=checks(),protocol_sha256=sha(HERE/'PROTOCOL.md'),
        test_episodes=len(test),models={},baselines={},contrasts={},
        shock_panel=dict(episodes=int(panel.sum()),clean_hidden_flips=int((panel&flip).sum()),
            observation_outliers=int((panel&noise).sum()),regime0=int((panel&(regime==0)).sum()),
            regime1=int((panel&(regime==1)).sum()),
            definition='observed change after three equal bits, preceding bit uncorrupted'))
    arrays=dict(target=target,regime=regime,hidden_current=state[:,63],oracle=oracle,
                oracle1=oracle1,oracle_joint_BCE=oracle_joint,shock_panel=panel,shock_flip=flip)
    metric_arrays={}
    for name,pp in [('oracle64',oracle),('oracle1',oracle1),('fair_coin',np.full_like(oracle,.5)),
                    ('copy_current',np.broadcast_to(test[:,63:64],oracle.shape).astype(float))]:
        metrics={}
        for j,k in enumerate(LAGS):
            ll=losses(pp[:,j],target[:,j]);metrics[str(k)]={m:float(v.mean()) for m,v in ll.items()}
        out['baselines'][name]=metrics
    out['baselines']['oracle64']['joint_H8_BCE']=float(oracle_joint.sum(1).mean())
    oracle_stay=np.where(test[:,63],oracle[:,0],1-oracle[:,0])
    out['shock_panel']['oracle_forecast_cause_AUROC']=auc(oracle_stay[panel],flip[panel])
    out['shock_panel']['oracle_stay_by_cause']={name:float(oracle_stay[panel&mask].mean())
        for name,mask in [('flip',flip),('outlier',noise)]}
    raw_stats,_=probe(fit[:,63:64].astype(float),test[:,63:64].astype(float),fit_y,test_y)
    out['baselines']['current_bit_diagnostic_reader']=raw_stats
    identities=[]
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}_seed{seed}';folder=HERE/'runs'/name
            identity=json.loads((folder/'identity.json').read_text())
            complete=json.loads((folder/'complete.json').read_text())
            for path,pin in identity['source_sha256'].items(): assert sha(HERE/path)==pin
            assert sha(folder/'step4000.pt')==complete['checkpoint_sha256']
            checkpoint=torch.load(folder/'step4000.pt',map_location='cpu',weights_only=False)
            model=Predictor();model.load_state_dict(checkpoint['model']);model.eval()
            assert state_sha(model.state_dict())==complete['final_model_sha256']
            assert sum(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())==0
            h,p,joint=infer(model,test,arm,True)
            fit_h,_,_=infer(model,fit,arm)
            before=state_sha(model.state_dict())
            reader,reader_p=probe(fit_h,h,fit_y,test_y)
            assert before==state_sha(model.state_dict())
            altered=test[:32].copy();altered[:,64:]=1-altered[:,64:]
            _,alt,_=infer(model,altered,arm)
            assert np.nanmax(np.abs(alt-p[:32]))==0
            row=dict(future={},diagnostic_reader=reader,weights_unchanged_by_reader=True,
                     future_input_leakage_maxabs=0.,BN_modules=0,
                     joint_H8_BCE=float(joint.sum(1).mean()),
                     joint_H8_excess_vs_oracle=float((joint-oracle_joint).sum(1).mean()))
            metric_arrays[name]={}
            for j,k in enumerate(LAGS):
                if arm=='next64' and j:continue
                ll=losses(p[:,j],target[:,j]);ol=losses(oracle[:,j],target[:,j])
                row['future'][str(k)]={m:float(v.mean()) for m,v in ll.items()}
                row['future'][str(k)]['probability_MSE_vs_oracle64']=float(((p[:,j]-oracle[:,j])**2).mean())
                metric_arrays[name][str(k)]=ll
            stay=np.where(test[:,63],p[:,0],1-p[:,0])
            row['shock_panel']=dict(forecast_cause_AUROC=auc(stay[panel],flip[panel]),
                mean_stay_by_cause={cause:float(stay[panel&mask].mean())
                    for cause,mask in [('flip',flip),('outlier',noise)]},
                probability_MSE_vs_oracle=float(((stay[panel]-oracle_stay[panel])**2).mean()))
            out['models'][name]=row
            arrays[name+'_forecast']=p;arrays[name+'_reader']=reader_p;arrays[name+'_joint_BCE']=joint
            identities.append(dict(seed=seed,arm=arm,initial=identity['initial_sha256'],
                order=complete['batch_order_sha256'],queries=complete['query_schedule_sha256']))
            print(json.dumps(dict(name=name,H1_Brier=row['future']['1']['Brier'],
                H1_BCE=row['future']['1']['BCE'],shock_AUC=row['shock_panel']['forecast_cause_AUROC'],
                readers=reader)),flush=True)
    for seed in SEEDS:
        rows=[r for r in identities if r['seed']==seed]
        for key in ('initial','order','queries'):assert len({r[key] for r in rows})==1
    out['checks']['matched_initialization_data_order_and_query_schedule']=identities
    for lhs,rhs in [('multi64','multi1'),('next64','multi1'),('multi64','next64')]:
        row={}
        for metric in ('Brier','BCE'):
            per_seed=np.stack([metric_arrays[f'{lhs}_seed{s}']['1'][metric]-
                               metric_arrays[f'{rhs}_seed{s}']['1'][metric] for s in SEEDS])
            row[metric]=interval(per_seed.mean(0))
            row[metric]['seed_means']=per_seed.mean(1).tolist()
            row[metric]['interval_scope']='episodes conditional on these three fitted models; not a seed-population CI'
        out['contrasts'][lhs+'_minus_'+rhs+'_H1']=row
    out['complete']=True
    out['timestamp']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    np.savez_compressed(HERE/'test_predictions.npz',**arrays)
    out['artifacts_sha256']={p:sha(HERE/p) for p in ['evaluate.py','test_predictions.npz','data_manifest.json']}
    json_write(HERE/'results.json',out)
    print(json.dumps({'complete':True,'contrasts':out['contrasts']}),flush=True)


if __name__=='__main__':main()
