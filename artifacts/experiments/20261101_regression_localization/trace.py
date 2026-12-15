"""D1 in PLAN.md: frozen native full-model timeline and exact joint reward/death readout."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse, hashlib, importlib, json, time
from pathlib import Path
import numpy as np
import torch
from saccade import model as M, train as TR
from saccade.eval import s1 as S, gates as G

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
AI=importlib.import_module('artifacts.experiments.20261030_actor_interface.interface')
PM=importlib.import_module('artifacts.experiments.20261030_fovea_placement.placement_map')
DEVICE=torch.device('cuda')
CLASSES=('random','risky','adjacent','sapling_context','ach_PLACE_TABLE','ach_WAKE_UP',
         'ach_DEFEAT_ZOMBIE','ach_EAT_COW','ach_DEFEAT_SKELETON')
WORLDS={'p1f': ROOT/'artifacts/experiments/20261030_p1_guided/run',
        'beta': ROOT/'artifacts/experiments/20261101_beta_tsp/run',
        'original': ROOT/'artifacts/saccade_m0/p1_world1'}


@torch.no_grad()
def marginal_death(ob,h,p):
    """Exactly sum the native conditional over every reward bin. Bound temporary memory."""
    ans=torch.zeros(len(h),device=h.device,dtype=torch.float32)
    for k in range(0,ob.bins,32):
        r=ob.bin_value[k:k+32]
        hh=h[:,None].expand(-1,len(r),-1)
        dd=1-torch.sigmoid(ob.cont_logit(hh,r[None].expand(len(h),-1)).float())
        ans+=(p[:,k:k+len(r)]*dd).sum(-1)
    return ans


@torch.no_grad()
def read(model,cfg,bp,parts,fix,truth):
    ob=model.outcome
    with TR.autocast(DEVICE,cfg):
        emb=model.belief.percept_embed(M.Percept(*parts,fix))
        feat=torch.cat([bp,emb],-1)
        h=ob.features(bp,emb).float()
        p=ob.bin_logp(h).exp()
        d=marginal_death(ob,h,p)
        dc=1-torch.sigmoid(ob.cont_logit(h,truth).float())
        ret={'reward_pos':p[:,ob.bin_value>.5].sum(-1),
             'reward_neg':p[:,ob.bin_value<-.05].sum(-1),
             'reward_mean':(p*ob.bin_value).sum(-1),
             'death_joint':d,'death_oracle_reward':dc,
             'reward_true_p':p.gather(-1,ob.bin_of(truth)[:,None])[:,0]}
    return {k:v.float().cpu().numpy() for k,v in ret.items()},feat.half().cpu().numpy(),h,p


@torch.no_grad()
def mc_check(model,cfg,h,p):
    """Independent Monte Carlo instrument check, not an experimental endpoint."""
    ob=model.outcome
    h=h[:4];p=p[:4]
    with TR.autocast(DEVICE,cfg):
        exact=marginal_death(ob,h,p)
        gen=torch.Generator(device=DEVICE).manual_seed(611101)
        ix=torch.multinomial(p,10000,replacement=True,generator=gen)
        vals=[]
        for j in range(len(h)):
            z=1-torch.sigmoid(ob.cont_logit(h[j:j+1].expand(10000,-1),ob.bin_value[ix[j]]).float())
            avg,se=z.mean(),z.std()/np.sqrt(len(z))
            err=(avg-exact[j]).abs()
            assert err<=5*se+3e-4,(float(err),float(se))
            vals.append({'exact':float(exact[j]),'mc':float(avg),'mc_se':float(se),'absolute_error':float(err)})
    return vals


@torch.no_grad()
def evaluate(model,cfg,enc,L,classes,draws):
    out={}; checks={}; so=np.r_[0,np.cumsum(L['ep_T']+1)]
    for ci,cl in enumerate(CLASSES):
        tuples=classes[cl]
        if not tuples:continue
        chunks=[]
        gen=torch.Generator(device=DEVICE).manual_seed(611110+ci)
        for start in range(0,len(tuples),max(1,128//draws)):
            batch=tuples[start:start+128//draws]
            br=[r for r in batch for _ in range(draws)]
            take=lambda k,dt:torch.stack([enc[e][k][t+dt] for e,t in br]).to(DEVICE)
            cache=model.denoiser.new_cache()
            with TR.autocast(DEVICE,cfg):
                for dt in range(-8,0):
                    x=tuple(take(k,dt).float()[:,None] for k in ('p','g','v'))
                    cache=M.context_pass(model.denoiser,x,take('prev_action',dt)[:,None],
                        model.belief.memory(take('bp',dt).float())[:,None],take('fix',dt)[:,None],cache,cfg,gen)
                bp=take('bp',0).float();fix=take('fix',0);truth=take('reward',0).float()
                shapes=[tuple(enc[0][k].shape[1:]) for k in ('p','g','v')]
                x=M.sample(model.denoiser,shapes,take('prev_action',0)[:,None],
                    model.belief.memory(bp)[:,None],fix[:,None],cache,cfg,gen)
            actual=tuple(take(k,0).float() for k in ('p','g','v'))
            generated=tuple(z[:,0].float() for z in x)
            a,af,_,_=read(model,cfg,bp,actual,fix,truth)
            b,bf,h,p=read(model,cfg,bp,generated,fix,truth)
            if cl=='risky' and start==0:checks['marginal_mc']=mc_check(model,cfg,h,p)
            if cl=='random' and start==0:
                aa,_,_,_=read(model,cfg,bp,actual,fix,truth)
                checks['real_head_repeat_max']=max(float(np.max(abs(a[k]-aa[k]))) for k in a)
                assert checks['real_head_repeat_max']<1e-5
            assert min(a['death_joint'].min(),b['death_joint'].min())>=-1e-6
            assert max(a['death_joint'].max(),b['death_joint'].max())<=1+1e-6
            gl=np.array([so[e]+t for e,t in br])
            rec={'episode':np.array([e for e,t in br]),'t':np.array([t for e,t in br]),
                 'reward':truth.cpu().numpy(),'death':take('terminated',0).cpu().numpy(),
                 'light':L['s_light'][gl],'real_features':af,'gen_features':bf,
                 **{f'real_{k}':v for k,v in a.items()},**{f'gen_{k}':v for k,v in b.items()}}
            chunks.append(rec)
        out[cl]={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    return out,checks


def summarise(raw,draws):
    out={}
    for cl,z in raw.items():
        ep=z['episode'][::draws];n=len(ep)
        est=lambda v:G.estimate(np.asarray(v).reshape(n,draws).mean(1),np.ones(n,bool),ep)
        r={k:est(v) for k,v in z.items() if k.startswith(('real_','gen_')) and not k.endswith('features')}
        r['histories']=n;r['episodes']=len(np.unique(ep))
        r['recorded_death']=est(z['death']);r['recorded_positive_reward']=est(z['reward']>.5)
        target=(z['reward']>.5).reshape(n,draws)[:,0]
        death=z['death'].reshape(n,draws)[:,0]
        for kind in ('real','gen'):
            p=z[kind+'_reward_pos'].reshape(n,draws).mean(1)
            q=z[kind+'_death_joint'].reshape(n,draws).mean(1)
            r[kind+'_reward_brier']=G.estimate((p-target)**2,np.ones(n,bool),ep)
            r[kind+'_death_brier']=G.estimate((q-death)**2,np.ones(n,bool),ep)
            pr=z[kind+'_reward_true_p'].reshape(n,draws).mean(1)
            r[kind+'_reward_nll']=G.estimate(-np.log(pr.clip(1e-30)),np.ones(n,bool),ep)
        out[cl]=r
    return out


@torch.no_grad()
def noise(model,cfg):
    folder=ROOT/'artifacts/experiments/20261031_grounding_loss_review/followup'
    meta=json.loads((folder/'panel.json').read_text()); frames=np.load(folder/'panel.npz')['frames']
    out=[]
    for im,row in zip(frames,meta['rows']):
        with TR.autocast(DEVICE,cfg):
            pp=model.perception(torch.as_tensor(im,device=DEVICE),torch.tensor([[5,4]]*8,device=DEVICE))
        out.append({**row,'p_variance':float(pp.p.float()[:,:63].var(0,unbiased=False).mean())})
    return out


def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--only')
    args=a.parse_args(); torch.set_num_threads(4)
    outdir=HERE/('smoke' if args.smoke else 'timeline');outdir.mkdir(parents=True,exist_ok=True)
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),12 if args.smoke else 200)
    full=AI.classes(L,np.random.default_rng(2031));rng=np.random.default_rng(611102)
    classes={}
    for cl in CLASSES:
        rows=full[cl];cap=8 if args.smoke else 512 if cl=='random' else 256
        classes[cl]=[rows[i] for i in sorted(rng.choice(len(rows),min(cap,len(rows)),replace=False))]
    (outdir/'contexts.json').write_text(json.dumps(classes,indent=1))
    rules={int(k):tuple(v) for k,v in json.loads((PM.HERE/'map.json').read_text())['rule'].items()}
    jobs=[(w,k) for w in ('p1f','beta','original') for k in ((10,) if args.smoke else (1,5,10) if w=='original' else (1,3,5,10))]
    if args.only:jobs=[(w,k) for w,k in jobs if f'{w}{k:02d}' in args.only.split(',')]
    summary={'protocol_sha256':TR.file_sha256(HERE/'PLAN.md'),'script_sha256':TR.file_sha256(Path(__file__)),
             'dev_labels_sha256':TR.file_sha256(S.LABELS/'s0_dev_labels.npz'),'episodes':len(L['ep_T']),
             'classes':{c:len(v) for c,v in classes.items()},'draws':2,'models':{}}
    for world,k in jobs:
        path=WORLDS[world]/f'ckpt_{k:02d}.pt';tag=f'{world}{k:02d}';start=time.time()
        model,cfg=AI.load(path)
        result={'checkpoint':str(path),'sha256':TR.file_sha256(path),'noise':noise(model,cfg),'policies':{}}
        for policy in ('random','guided'):
            encstart=time.time()
            enc=S.encode(model,L,cfg,windows=PM.window_of_state(L,rules) if policy=='guided' else None)
            et=time.time()-encstart
            raw,checks=evaluate(model,cfg,enc,L,classes,2)
            np.savez_compressed(outdir/f'{tag}_{policy}.npz',**{f'{c}__{key}':v for c,z in raw.items() for key,v in z.items()})
            result['policies'][policy]={'classes':summarise(raw,2),'checks':checks,'encode_seconds':et,'seconds':time.time()-encstart}
            print(tag,policy,'seconds',round(time.time()-encstart,1),'encode',round(et,1),flush=True)
            for c in ('risky','ach_PLACE_TABLE','ach_WAKE_UP'):
                if c not in raw:continue
                z=result['policies'][policy]['classes'][c]
                print(c,{q:round(z[q]['est'],4) for q in ('real_reward_pos','gen_reward_pos','real_death_joint','real_death_oracle_reward','gen_death_joint','gen_death_oracle_reward')},flush=True)
            del enc,raw
        result['seconds']=time.time()-start
        summary['models'][tag]=result
        (outdir/f'{tag}.json').write_text(json.dumps(result,indent=1))
        (outdir/'summary.json').write_text(json.dumps(summary,indent=1))
        del model;torch.cuda.empty_cache()
    print('finished',outdir,flush=True)


if __name__=='__main__':main()
