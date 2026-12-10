"""FIELD_PLAN.md: qualified linear awake-state functional through the native denoiser."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json
from pathlib import Path
import numpy as np
import torch
from saccade import model as M,data as D,train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
AN=importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.analyze')
CH=importlib.import_module('artifacts.experiments.20261030_decoder_diagnosis.checks')
HERE=Path(__file__).resolve().parent
DEV=torch.device('cuda')
SIGMAS=(.1,.377,1.,3.5,6.67)


def features(parts):return torch.cat([parts[0][...,:63,:].float().mean(-2),parts[2].float()],-1)


@torch.no_grad()
def fit_reader(model,cfg):
    L=dict(np.load(S.LABELS/'s0_train400_labels.npz'));so=np.r_[0,np.cumsum(L['ep_T']+1)]
    xx=[];yy=[];ev=[]
    for e,ep in enumerate(S.episodes(L)):
        frames=D.RP.episode_fields(ep.shard,ep.slot)['observations']
        for a in range(0,len(frames),512):
            im=frames[a:a+512].to(DEV);fix=torch.tensor([[5,4]]*len(im),device=DEV)
            with TR.autocast(DEV,cfg):p=model.perception(im,fix)
            g=np.arange(so[e]+a,so[e]+a+len(im));good=L['s_light'][g]>=.7
            xx.append(features(p.parts()).cpu().numpy()[good]);yy.append((~L['s_sleep'][g].astype(bool))[good]);ev.append(np.full(good.sum(),e))
    x=np.concatenate(xx);y=np.concatenate(yy).astype(float);ep=np.concatenate(ev);m=ep<300
    mu=x[m].mean(0);sd=x[m].std(0).clip(.0001);z=(x[m]-mu)/sd;z=np.c_[z,np.ones(len(z))]
    reg=np.eye(z.shape[1])*.001;reg[-1,-1]=0
    beta=np.linalg.solve(z.T@z+reg,z.T@y[m]);w=beta[:-1]/sd;b=beta[-1]-mu@w
    val=x[~m]@w+b;truth=y[~m].astype(bool);pred=val>=.5
    acc=[float((pred[truth]==truth[truth]).mean()),float((pred[~truth]==truth[~truth]).mean())]
    return torch.tensor(w,dtype=torch.float32,device=DEV),float(b),{'validation_balanced_accuracy':float(np.mean(acc)),
        'awake_recall':acc[0],'asleep_recall':acc[1],'weights':w.tolist(),'bias':float(b),'fit_frames':int(m.sum()),'val_frames':int((~m).sum())}


def contexts(L):
    so=np.r_[0,np.cumsum(L['ep_T']+1)];out={'wake9':[],'stay8':[]}
    pos=L['s_pos'];zp=L['s_zombies_p'];zm=L['s_zombies_m'];adj=(zm&(abs(zp-pos[:,None]).sum(-1)<=3)).any(1)
    vis={k:(L[f's_{k}_m']&(abs(L[f's_{k}_p']-pos[:,None])<=np.array([3,4])).all(-1)).any(1) for k in ('skeletons','arrows')}
    import craftax.craftax_classic.constants as C
    for e,n in enumerate(L['ep_T']):
        for t in range(8,int(n)+1):
            g=so[e]+t-1
            if not L['s_sleep'][g] or L['s_ach'][g,C.Achievement.WAKE_UP.value] or min(L['s_light'][g],L['s_light'][g+1])<.7:continue
            if L['s_body'][g,3]>=9:out['wake9'].append((e,t))
            elif L['s_body'][g,3]==8 and not adj[g] and not vis['skeletons'][g] and not vis['arrows'][g]:out['stay8'].append((e,t))
    rng=np.random.default_rng(611140)
    for k,rr in out.items():
        if len(rr)>256:out[k]=[rr[i] for i in sorted(rng.choice(len(rr),256,replace=False))]
    return out


@torch.no_grad()
def run(model,cfg,enc,rows,w,b,templates):
    out={k:[] for k in ('ep','t','real','production','previous','energy_truth','energy_decoded','den_raw','den_clamp')}
    gen=torch.Generator(device=DEV).manual_seed(611141)
    score=lambda parts:(features(parts)@w+b).float().cpu()
    for a in range(0,len(rows),32):
        br=[r for r in rows[a:a+32] for _ in range(4)]
        take=lambda k,dt:torch.stack([enc[e][k][t+dt] for e,t in br]).to(DEV)
        cache=model.denoiser.new_cache()
        with TR.autocast(DEV,cfg):
            for dt in range(-8,0):
                xx=tuple(take(k,dt).float()[:,None] for k in ('p','g','v'))
                cache=M.context_pass(model.denoiser,xx,take('prev_action',dt)[:,None],model.belief.memory(take('bp',dt).float())[:,None],take('fix',dt)[:,None],cache,cfg,gen)
            bp=take('bp',0).float();mem=model.belief.memory(bp)[:,None];fix=take('fix',0)[:,None];act=take('prev_action',0)[:,None]
            target=tuple(take(k,0).float() for k in ('p','g','v'));prev=tuple(take(k,-1).float() for k in ('p','g','v'))
            sampled=M.sample(model.denoiser,[tuple(z.shape[1:]) for z in target],act,mem,fix,cache,cfg,gen)
            out['real'].append(score(target));out['production'].append(score(tuple(z[:,0] for z in sampled)));out['previous'].append(score(prev))
            fx=torch.tensor([[7,3]]*len(br),device=DEV);cell=M.window(fx)
            mt,_=model.pixels(model.tsp.predict(take('bp',-1).float(),prev[0],prev[2],cell),prev[2],cell)
            slot=(cell==66).long().argmax(-1);pixels=(mt.float()[torch.arange(len(br)),slot].clamp(-1,1)+1)*127.5
            values,pics=templates[66];ix=torch.cdist(pixels,pics.to(DEV)).argmin(-1)
            out['energy_decoded'].append(torch.as_tensor(values,device=DEV)[ix].cpu())
            raw=[];clipped=[]
            for sig in SIGMAS:
                z=tuple(v[:,None]+sig*torch.randn(v[:,None].shape,device=DEV,generator=gen) for v in target)
                cs,co,ci,cn=M.precondition(torch.full((len(br),1),sig,device=DEV),cfg['edm']['sigma_data'])
                ff,_=model.denoiser.step(tuple(M._bcast(ci,v)*v for v in z),cn,act,mem,fix,cache)
                dd=tuple(M._bcast(cs,v)*v+M._bcast(co,v)*f.float() for v,f in zip(z,ff))
                raw.append(score(tuple(v[:,0] for v in dd)))
                clipped.append(score(tuple(v[:,0].clamp(-3,3) for v in dd)))
            out['den_raw'].append(torch.stack(raw,1));out['den_clamp'].append(torch.stack(clipped,1))
        out['ep'].append(torch.tensor([e for e,t in br]));out['t'].append(torch.tensor([t for e,t in br]))
    return {k:torch.cat(v).numpy() for k,v in out.items() if v}


def main():
    torch.set_num_threads(4);outdir=HERE/'field';outdir.mkdir(exist_ok=True)
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200);so=np.r_[0,np.cumsum(L['ep_T']+1)]
    rr=contexts(L);tpl=CH.templates(dict(np.load(S.LABELS/'s0_train400_labels.npz')))
    (outdir/'contexts.json').write_text(json.dumps(rr,indent=1))
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    res={'plan_sha256':TR.file_sha256(HERE/'FIELD_PLAN.md'),'sigmas':SIGMAS,'models':{}}
    for world in ('p1f','beta'):
        model,cfg=T.AI.load(T.WORLDS[world]/'ckpt_10.pt');model.requires_grad_(False)
        w,b,fit=fit_reader(model,cfg);z=res['models'][world]={'reader':fit,'policies':{}}
        print(world,'reader',fit['validation_balanced_accuracy'],flush=True)
        for policy in ('random','guided'):
            enc=S.encode(model,L,cfg,windows=T.PM.window_of_state(L,rules) if policy=='guided' else None)
            dx=np.concatenate([np.concatenate([x['p'].float()[:,:63].mean(1).numpy(),x['v'].float().numpy()],1) for x in enc])
            pred=dx@w.cpu().numpy()+b;good=L['s_light']>=.7;truth=~L['s_sleep'].astype(bool)
            recalls=[float(((pred[good&truth]>=.5)==truth[good&truth]).mean()),
                     float(((pred[good&~truth]>=.5)==truth[good&~truth]).mean())]
            z.setdefault('dev_reader',{})[policy]={'balanced_accuracy':float(np.mean(recalls)),
                'awake_recall':recalls[0],'asleep_recall':recalls[1]}
            z['policies'][policy]={}
            for cl,rows in rr.items():
                raw=run(model,cfg,enc,rows,w,b,tpl)
                ep=raw['ep'];g=so[ep]+raw['t'];raw['energy_truth']=L['s_body'][g-1,3];raw['awake_truth']=~L['s_sleep'][g].astype(bool)
                np.savez_compressed(outdir/f'{world}_{policy}_{cl}.npz',**raw)
                est=lambda v:AN.estimate(np.asarray(v),ep)
                a=z['policies'][policy][cl]={'contexts':len(rows),'real':est(raw['real']),'production':est(raw['production']),
                    'previous':est(raw['previous']),'energy_accuracy':float((raw['energy_truth']==raw['energy_decoded']).mean()),
                    'actual_awake':float(raw['awake_truth'].mean()),'by_sigma':{}}
                for i,s in enumerate(SIGMAS):a['by_sigma'][str(s)]={k:est(raw[k][:,i]) for k in ('den_raw','den_clamp')}
                print(world,policy,cl,'real/prod',round(a['real']['mean'],3),round(a['production']['mean'],3),
                      'energy',a['energy_accuracy'],'field',{s:round(x['den_raw']['mean'],3) for s,x in a['by_sigma'].items()},flush=True)
            (outdir/'summary.json').write_text(json.dumps(res,indent=1))
            del enc
        del model;torch.cuda.empty_cache()
    print('DONE',outdir,flush=True)


if __name__=='__main__':main()
