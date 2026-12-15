"""READOUT_PLAN.md: bounded frozen-native-input accessibility test, not a world-model repair."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import copy, importlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from saccade import model as M, train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
HERE=Path(__file__).resolve().parent
DEV=torch.device('cuda')


@torch.no_grad()
def inputs(model,cfg,L,windows):
    enc=S.encode(model,L,cfg,windows=windows)
    out={k:[] for k in ('x','r','d','ep')}
    for e,z in enumerate(enc):
        n=len(z['p'])-1
        for a in range(1,n+1,512):
            sl=slice(a,min(a+512,n+1))
            parts=[z[k][sl].float().to(DEV) for k in ('p','g','v')]
            with TR.autocast(DEV,cfg):
                emb=model.belief.percept_embed(M.Percept(*parts,z['fix'][sl].to(DEV)))
            x=torch.cat([z['bp'][sl].float().to(DEV),emb],-1)
            out['x'].append(x.half().cpu());out['r'].append(z['reward'][sl]);out['d'].append(z['terminated'][sl])
            out['ep'].append(torch.full((len(x),),e))
    return {k:torch.cat(v) for k,v in out.items()}


def loss(head,x,r,d,cfg):
    with TR.autocast(DEV,cfg):
        h=head.trunk(x).float()
        reward=-head.reward_logp(h,r).mean()
        cont=F.binary_cross_entropy_with_logits(head.cont_logit(h,r).float(),(~d).float())
    return reward,cont


@torch.no_grad()
def validation(head,E,cfg):
    tot=np.zeros(2);n=0
    for ix in torch.arange(len(E['x'])).split(2048):
        r,c=loss(head,E['x'][ix].to(DEV),E['r'][ix].to(DEV),E['d'][ix].to(DEV),cfg)
        tot+=np.array([float(r),float(c)])*len(ix);n+=len(ix)
    return {'reward_nll':float(tot[0]/n),'continuation_bce_oracle_reward':float(tot[1]/n),'frames':n}


@torch.no_grad()
def predict(head,x,truth,cfg):
    allr={k:[] for k in ('reward_pos','reward_neg','reward_mean','death_joint','death_oracle_reward','reward_true_p')}
    for ix in torch.arange(len(x)).split(512):
        xx=torch.as_tensor(x[ix],device=DEV).float();rr=torch.as_tensor(truth[ix],device=DEV).float()
        with TR.autocast(DEV,cfg):
            h=head.trunk(xx).float();p=head.bin_logp(h).exp()
            q={'reward_pos':p[:,head.bin_value>.5].sum(-1),'reward_neg':p[:,head.bin_value<-.05].sum(-1),
               'reward_mean':(p*head.bin_value).sum(-1),'death_joint':T.marginal_death(head,h,p),
               'death_oracle_reward':1-torch.sigmoid(head.cont_logit(h,rr).float()),
               'reward_true_p':p.gather(-1,head.bin_of(rr)[:,None])[:,0]}
        for k,v in q.items():allr[k].append(v.float().cpu().numpy())
    return {k:np.concatenate(v) for k,v in allr.items()}


def evaluate(head,cfg,world,label,out):
    res={}
    for policy in ('random','guided'):
        z=np.load(HERE/f'timeline/{world}10_{policy}.npz');raw={}
        for cl in T.CLASSES:
            fields={k.split('__',1)[1]:z[k] for k in z.files if k.startswith(cl+'__')}
            if not fields:continue
            for source in ('real','gen'):
                q=predict(head,fields[source+'_features'],fields['reward'],cfg)
                fields.update({source+'_'+k:v for k,v in q.items()})
            raw[cl]=fields
        np.savez_compressed(out/f'{world}_{label}_{policy}.npz',**{f'{cl}__{k}':v for cl,d in raw.items()
                          for k,v in d.items() if not k.endswith('features')})
        res[policy]=T.summarise(raw,2)
    return res


def main():
    torch.set_num_threads(4)
    out=HERE/'readout';out.mkdir(exist_ok=True)
    file=S.LABELS/'s0_train400_labels.npz';L=dict(np.load(file));assert len(L['ep_T'])==400
    dev=dict(np.load(S.LABELS/'s0_dev_labels.npz'))
    assert not set(zip(L['ep_shard'],L['ep_slot']))&set(zip(dev['ep_shard'],dev['ep_slot']))
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    result={'plan_sha256':TR.file_sha256(HERE/'READOUT_PLAN.md'),'script_sha256':TR.file_sha256(Path(__file__)),
            'train400_sha256':TR.file_sha256(file),'worlds':{},'scope':'frozen joint belief/percept features; accessibility, not a world repair'}
    for world in ('p1f','beta'):
        path=T.WORLDS[world]/'ckpt_10.pt';model,cfg=T.AI.load(path);model.requires_grad_(False)
        rr=result['worlds'][world]={'checkpoint_sha256':TR.file_sha256(path),'baseline':evaluate(model.outcome,cfg,world,'native',out),'arms':{}}
        weight=1/float(model.harmoniser.log_sigma.exp()[2]);optcfg=cfg['optimizer']
        for policy in ('random','guided'):
            E=inputs(model,cfg,L,T.PM.window_of_state(L,rules) if policy=='guided' else None)
            train={k:v[E['ep']<300].to(DEV) for k,v in E.items() if k!='ep'}
            val={k:v[E['ep']>=300] for k,v in E.items() if k!='ep'}
            for seed in (611120,611121):
                tag=f'{policy}_{seed}';head=copy.deepcopy(model.outcome).float().requires_grad_(True)
                decayed={id(m.weight) for m in head.modules() if isinstance(m,torch.nn.Linear)}
                groups=[{'params':[p for p in head.parameters() if (id(p) in decayed)==b],
                         'weight_decay':optcfg['weight_decay'] if b else 0.} for b in (True,False)]
                opt=torch.optim.AdamW(groups,lr=optcfg['lr'],betas=tuple(optcfg['betas']),eps=optcfg['eps'])
                gen=torch.Generator(device=DEV).manual_seed(seed);history=[];start=time.time()
                history.append({'step':0,**validation(head,val,cfg)})
                for step in range(600):
                    ix=torch.randint(len(train['x']),(1024,),generator=gen,device=DEV)
                    opt.zero_grad(set_to_none=True)
                    r,c=loss(head,train['x'][ix],train['r'][ix],train['d'][ix],cfg)
                    (weight*(r+c)).backward()
                    gn=float(torch.nn.utils.clip_grad_norm_(head.parameters(),optcfg['grad_clip']))
                    opt.step()
                    if (step+1)%100==0:history.append({'step':step+1,'grad_norm':gn,**validation(head,val,cfg)})
                pred=evaluate(head,cfg,world,tag,out)
                rr['arms'][tag]={'validation':history,'seconds':time.time()-start,'evaluation':pred}
                torch.save({'outcome':head.state_dict(),'cfg':cfg,'parent':str(path),'parent_sha256':rr['checkpoint_sha256'],
                            'input_policy':policy,'seed':seed,'updates':600,'scope':'diagnostic head only'},out/f'{world}_{tag}.pt')
                (out/'summary.json').write_text(json.dumps(result,indent=1))
                print(world,tag,'seconds',round(time.time()-start,1),'val',history[-1],flush=True)
                for pol in ('random','guided'):
                    print(pol,{cl:(round(pred[pol][cl]['real_reward_pos']['est'],4),round(pred[pol][cl]['gen_reward_pos']['est'],4))
                          for cl in ('ach_PLACE_TABLE','ach_WAKE_UP')},flush=True)
                del head,opt
            del E,train,val
        del model;torch.cuda.empty_cache()
    print('DONE',out,flush=True)


if __name__=='__main__':main()
