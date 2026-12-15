"""CPU analysis of the single predeclared frozen run. No fitting/tuning of world or semantic readers."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr

HERE=Path(__file__).resolve().parent
RECIPES=('base5','max20','prefix20')

def bootstrap(x, ep):
    x,ep=np.asarray(x,float),np.asarray(ep)
    unique=np.unique(ep)
    sums=np.array([x[ep==e].sum() for e in unique]);ns=np.array([(ep==e).sum() for e in unique])
    ix=np.random.default_rng(110607).integers(0,len(unique),(2000,len(unique)))
    vals=sums[ix].sum(1)/ns[ix].sum(1)
    return {'mean':float(x.mean()),'ci95':np.quantile(vals,[.025,.975]).tolist(),'episodes':len(unique),'pairs':len(x)}

def events(data,kind,n):
    prob=data['final_probability'].numpy()
    return prob.argmax(-1)==(n+1 if kind in ('coal','wood') else 0)

def scores(data,kind,n,which):
    ps=data[which][0].numpy()
    return ps[:,n+1] if kind in ('coal','wood') else ps[:,0]

def conditional_auc(sc,ev):
    # Within-scene only: compare outcomes among independent seeds of the SAME conditioning/background.
    a,w=[],[]
    for s,y in zip(sc,ev):
        if y.any() and (~y).any():
            a.append(roc_auc_score(y,s));w.append(int(y.sum()*(~y).sum()))
    return {'auc':float(np.average(a,weights=w)) if w else None,'mixed_scenes':len(w),
            'within_scene_seed_pairs':sum(w)}

def main(smoke=False):
    outdir=HERE/('smoke' if smoke else 'readings')
    run=torch.load(outdir/'raw.pt',map_location='cpu',weights_only=False)
    rows=run['rows']; out={'K':run['K'],'groups':{},'noise_association':{},'first_vs_final':{},'geometry':{},
                         'posthoc_readout_validation':{}}
    for kind in ('sleep','energy','coal','wood'):
        group=[r for r in rows if r['kind']==kind]
        if not group:continue
        for subset in ('all',*(['day','night'] if kind=='sleep' else ['1','2','3'] if kind in ('coal','wood') else [])):
            rs=group if subset=='all' else [r for r in group if r['stratum']==subset or
                (kind in ('coal','wood') and str(r['truth']['count'][1])==subset)]
            if not rs:continue
            ep=[r['e'] for r in rs];gout={}
            rates={}
            for recipe in RECIPES:
                rates[recipe]=np.array([[events(r['members'][m][recipe],kind,r['truth']['count'][1] if kind in ('coal','wood') else 0).mean()
                                      for m in (0,1)] for r in rs])
                gout[recipe]={str(m):bootstrap(rates[recipe][:,m],ep) for m in (0,1)}
                # For counts the correct contrast is DO minus NOOP; sleep/energy awake minus asleep.
                orient=-1 if kind in ('coal','wood') else 1
                gout[recipe]['correct_contrast']=bootstrap(orient*(rates[recipe][:,1]-rates[recipe][:,0]),ep)
                if recipe!='base5':
                    gout[recipe]['change_vs_base']={str(m):bootstrap(rates[recipe][:,m]-rates['base5'][:,m],ep) for m in (0,1)}
            out['groups'][f'{kind}/{subset}']=gout
        # Fixed-context association, independent of which backgrounds tend to wake.
        for m in (0,1):
            es,noise,initial,first,firstlabel,drates,finals=[],[],[],[],[],[],[]
            teachers={recipe:[] for recipe in RECIPES}
            projection_by_step={recipe:[] for recipe in RECIPES}
            state_by_step={recipe:[] for recipe in RECIPES}
            for r in group:
                n=r['truth']['count'][1] if kind in ('coal','wood') else 0
                d=r['members'][m]['base5'];ev=events(d,kind,n);es.append(ev)
                orient=-1 if kind in ('coal','wood') else 1
                noise.append(orient*d['initial_noise_projection'].numpy().ravel())
                delta=r['B']-r['A']
                pp,vv,hat=d['initial_input']
                x=torch.cat([pp[...,:63,:].flatten(-2),vv],-1) if kind not in ('coal','wood') else pp[...,70 if kind=='coal' else 68,:]
                initial.append(orient*((x*delta).sum(-1)/delta.norm()).numpy().ravel())
                f=orient*d['estimate_projection'][0].numpy().ravel()
                first.append(f)
                score=scores(d,kind,n,'estimate_probability');firstlabel.append(score>.5)
                drates.append(float(score.mean()));finals.append(float(ev.mean()))
                for recipe in RECIPES:
                    td=r['members'][m]['true_target_start'][recipe]
                    p=td['probability'].numpy()
                    targetclass=(n+1 if m==0 else n) if kind in ('coal','wood') else (1 if m==0 else 0)
                    teachers[recipe].append({'correct':float((p.argmax(-1)==targetclass).mean()),
                                            'event':float((p.argmax(-1)==(n+1 if kind in ('coal','wood') else 0)).mean()),
                                            'projection':float(td['projection'].mean())})
                    d2=r['members'][m][recipe]
                    projection_by_step[recipe].append([float(f.mean()) for f in d2['estimate_projection']])
                    state_by_step[recipe].append([(p.argmax(-1)==(n+1 if kind in ('coal','wood') else 0)).float().mean().item()
                                                 for p in d2['state_probability']])
            out['noise_association'][f'{kind}/{m}']={'initial_z':conditional_auc(noise,es),'actual_first_input':conditional_auc(initial,es),
                     'first_estimate_projection':conditional_auc(first,es),
                     'first_reader_label_agrees_with_final':float(np.mean(np.concatenate(firstlabel)==np.concatenate(es)))}
            out['first_vs_final'][f'{kind}/{m}']={'first_reader_mean':float(np.mean(drates)),
                  'final_event_mean':float(np.mean(finals)),
                  'same_seed_first_reader_vs_final_rate_r':float(pearsonr(drates,finals).statistic) if np.std(finals)>0 else None,
                  'teacher_first':{k:{s:float(np.mean([v[s] for v in values])) for s in ('correct','event','projection')}
                                   for k,values in teachers.items()},
                  'mean_projection_by_step':{k:np.mean(v,axis=0).tolist() for k,v in projection_by_step.items()},
                  'mean_state_event_by_step':{k:np.mean(v,axis=0).tolist() for k,v in state_by_step.items()}}
        geom={'median_pair_distance':float(np.median([r['delta_norm'] for r in group]))}
        if kind not in ('coal','wood'):
            ds=torch.stack([r['B']-r['A'] for r in group])
            dp=ds[:,:-8].reshape(len(group),63,16)
            geom['mean_channel_direction_fraction']=float(((dp.mean(1).square().sum(-1)*63)/ds.square().sum(-1)).median())
            geom['origin_projection_median']=float(torch.stack([(-r['A']*(r['B']-r['A'])).sum()/(r['B']-r['A']).square().sum() for r in group]).median())
            if kind=='sleep':
                geom['posthoc_day_night_origin_check']={}
                for light in ('day','night'):
                    ss=[r for r in group if r['stratum']==light]
                    aa=torch.stack([r['A'] for r in ss]);bb=torch.stack([r['B'] for r in ss]);dd=bb-aa
                    geom['posthoc_day_night_origin_check'][light]={
                        'median_distance':float(dd.norm(dim=-1).median()),
                        'mean_origin_position':float(((-aa*dd).sum(-1)/dd.square().sum(-1)).mean()),
                        'mean_asleep_norm':float(aa.norm(dim=-1).mean()),'mean_awake_norm':float(bb.norm(dim=-1).mean())}
        out['geometry'][kind]=geom
        if kind in ('sleep','energy'):
            # Post-hoc instrument check, no generation/fitting: same-background simulator endpoints provide
            # an independent geometric decision on full map, player-only and mean-map tokens.
            checks={}
            for recipe in RECIPES:
                all_data=[]
                for r in group:
                    for m in (0,1):
                        data=r['members'][m][recipe]
                        p,v=data['p'].float(),data['v'].float()
                        A,B=r['A'].float(),r['B'].float()
                        pa,pb=A[:-8].reshape(63,16),B[:-8].reshape(63,16)
                        main=events(data,kind,0)
                        values={}
                        for cue,xx,aa,bb in [('full',torch.cat([p[:,:63].flatten(1),v],-1),A,B),
                            ('player',p[:,31],pa[31],pb[31]),('map_mean',p[:,:63].mean(1),pa.mean(0),pb.mean(0))]:
                            projection=((xx-aa)*(bb-aa)).sum(-1)/(bb-aa).square().sum()
                            values[cue]=(projection.numpy()>.5)
                        all_data.append({'member':m,'main':main,'values':values,'confidence':data['final_probability'].max(-1).values.numpy()})
                checks[recipe]={}
                for m in (0,1):
                    dd=[d for d in all_data if d['member']==m]
                    checks[recipe][str(m)]={cue:{'awake':float(np.concatenate([d['values'][cue] for d in dd]).mean()),
                        'agree_main':float(np.concatenate([d['values'][cue]==d['main'] for d in dd]).mean())}
                        for cue in ('full','player','map_mean')}
                    checks[recipe][str(m)]['main_confidence_ge_95pct']=float(np.concatenate([d['confidence']>=.95 for d in dd]).mean())
            out['posthoc_readout_validation'][kind]=checks
    (outdir/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for name,res in out['groups'].items():
        if name.endswith('/all'):
            print(name,{k:[round(v[str(m)]['mean'],4) for m in (0,1)] for k,v in res.items()},flush=True)
    print('noise',json.dumps(out['noise_association'],indent=1),flush=True)

if __name__=='__main__':main('--smoke' in sys.argv)
