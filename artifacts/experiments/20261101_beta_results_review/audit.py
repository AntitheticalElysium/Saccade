"""Independent CPU audit of saved beta-TSP evidence; no model training or GPU use."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import hashlib, importlib, json, subprocess
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
B=ROOT/'artifacts/experiments/20261101_beta_tsp'
F=ROOT/'artifacts/experiments/20261030_p1_guided'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def load(p):return json.loads(Path(p).read_text())


def logs(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]


def main():
    torch.set_num_threads(2)
    out={'scope':'CPU-only independent recomputation of saved evidence; intervals conditional on trained seeds.',
         'checkpoints':{},'training':{}}
    for k in (1,5,10):
        a=torch.load(F/f'run/ckpt_{k:02d}.pt',weights_only=False,map_location='cpu')
        b=torch.load(B/f'run/ckpt_{k:02d}.pt',weights_only=False,map_location='cpu')
        cfg=json.loads(json.dumps(b['cfg']));teacher=cfg['heads']['pixel_decoder'].pop('tsp_mean_loss')
        r={'teacher':teacher,'config_minus_teacher_equal':cfg==a['cfg'],
           'seed_equal':a['world_seed']==b['world_seed'],'state_equal':same(a['state'],b['state']),
           'streams_equal':same(a['streams'],b['streams']),'rng_equal':same(a['rng'],b['rng']),
           'model_keys_shapes_equal':a['model'].keys()==b['model'].keys() and all(a['model'][n].shape==b['model'][n].shape for n in a['model']),
           'optimizer_groups_equal':same(a['opt']['param_groups'],b['opt']['param_groups']),
           'source_provenance_changes':{n:(a['provenance']['source_sha256'][n],b['provenance']['source_sha256'][n])
             for n in a['provenance']['source_sha256'] if a['provenance']['source_sha256'][n]!=b['provenance']['source_sha256'][n]},
           'corpus_manifest_equal':a['provenance']['manifest_sha256']==b['provenance']['manifest_sha256'],
           'change_targets_equal':a['provenance']['targets_sha256']==b['provenance']['targets_sha256']}
        for key in ('config_minus_teacher_equal','seed_equal','state_equal','streams_equal','rng_equal','model_keys_shapes_equal','optimizer_groups_equal','corpus_manifest_equal','change_targets_equal'):
            assert r[key], (k,key)
        assert set(r['source_provenance_changes'])=={'saccade/train.py','saccade/m0.yaml'}
        r['yaml_source_difference']='Comments only, verified in source.diff; complete parsed config minus treatment equal above.'
        out['checkpoints'][str(k)]=r
        del a,b
        print('checkpoint',k,'matched lineage/streams/RNG/config',flush=True)
    for n,p in [('p1f',F/'run/log.jsonl'),('beta',B/'run/log.jsonl')]:
        ll=logs(p);train=[x for x in ll if 'checkpoint' not in x];cp=[x for x in ll if 'checkpoint' in x]
        out['training'][n]={'logged_updates':len(train),'final_update':train[-1]['update'],'final_frames':train[-1]['frames'],
            'median_gradient_norm':float(np.median([x['grad_norm'] for x in train])),
            'checkpoint_monitor':[dict(checkpoint=x['checkpoint'],update=x['update'],frames=x['frames'],g1=x['monitor']['g1'],
                weights=[1/s for s in train[min(range(len(train)),key=lambda i:abs(train[i]['update']-x['update']))]['sigma']],
                encoder_grad_norms=x['encoder_grad_norms']) for x in cp]}
    la,lb=logs(F/'run/log.jsonl'),logs(B/'run/log.jsonl')
    out['training']['schedule_equal']=len(la)==len(lb) and all({k:x[k] for k in ('update','frames','steps','lr') if k in x}=={k:y[k] for k in ('update','frames','steps','lr') if k in y} for x,y in zip(la,lb))
    assert out['training']['schedule_equal']
    # Independently verify the manipulation from raw per-scene variances.
    pp={n:load(B/f'readings/codex/{n}10_panel.json')['rows'] for n in ('p1f','beta')}
    assert [(r['episode'],r['t']) for r in pp['p1f']]==[(r['episode'],r['t']) for r in pp['beta']]
    ref=load(ROOT/'artifacts/experiments/20261031_grounding_loss_review/followup/base10_panel.json')['rows']
    assert [(r['episode'],r['t']) for r in ref]==[(r['episode'],r['t']) for r in pp['p1f']]
    ids=[i for i,r in enumerate(ref) if r['stratum']=='dark']
    noise={n:np.array([rr[i]['sensor_variance']['p'] for i in ids]) for n,rr in [('original',ref),*pp.items()]}
    rng=np.random.default_rng(61101);ix=rng.integers(len(ids),size=(10000,len(ids)))
    ratio=noise['beta'][ix].mean(1)/noise['p1f'][ix].mean(1)
    out['night_noise']={'means':{n:float(v.mean()) for n,v in noise.items()},'beta_ratio':float(noise['beta'].mean()/noise['p1f'].mean()),
        'ratio_ci95':np.quantile(ratio,[.025,.975]).tolist(),'beta_relative_to_original':float(noise['beta'].mean()/noise['original'].mean()),
        'fraction_of_excess_variance_removed':float((noise['p1f'].mean()-noise['beta'].mean())/(noise['p1f'].mean()-noise['original'].mean())),
        'note':'Excess variance accounting is not a causal fraction of prediction error.'}
    # Reader/checkpoint ownership and identical sampler populations.
    out['readers']={}
    for n,p in [('p1f',F/'run'),('beta',B/'run')]:
        ss=load(p/'s1/results.json');rr=torch.load(p/'s1/results.reader.pt',weights_only=False,map_location='cpu')
        sh=sha(p/'ckpt_10.pt')
        assert ss['checkpoint_sha256']==rr['checkpoint_sha256']==sh
        out['readers'][n]={'checkpoint_sha256':sh,'reader_sha256':sha(p/'s1/results.reader.pt')}
    sp=load(B/'readings/codex/sampler_results.json')['models']
    for panel in ('counts','move'):
        assert sp['p1f10']['panels'][panel]['contexts']==sp['beta10']['panels'][panel]['contexts']
        assert sp['p1f10']['panels'][panel]['raw']['ep']==sp['beta10']['panels'][panel]['raw']['ep']
    assert all(c['production_max_abs_difference']==0 for m in sp.values() for c in m['checks'])
    # Counter sample unit/unknowns, rather than counting views as independent contexts.
    out['counters']={}
    for n in ('p1f10','beta10'):
        dd=load(B/f'readings/codex/{n}_counters.json')
        out['counters'][n]={}
        for gaze,rr in dd.items():
            ids2={(r['episode'],r['kind'],r['group'],r['start']) for r in rr}
            out['counters'][n][gaze]={'samples':len(rr),'unique_record_descriptors':len(ids2),'episodes':len({r['episode'] for r in rr}),
                'unknown':sum(not r['generated_supported'] for r in rr),'real_supported_correct':sum(r['real_supported'] and r['real_decoded']==r['truth'] for r in rr)}
    # Slice the actor interface into valid pre-outcome contexts versus outcome-selected recall diagnostics.
    out['interface']={}
    selected=('random','risky','adjacent','sapling_context','ach_PLACE_TABLE','ach_WAKE_UP','ach_DEFEAT_ZOMBIE','ach_EAT_COW','ach_DEFEAT_SKELETON','ach_COLLECT_STONE','ach_COLLECT_COAL','ach_COLLECT_IRON','ach_COLLECT_WOOD','ach_COLLECT_DRINK')
    for policy in ('random','guided'):
        d=load(B/f'readings/interface_{policy}.json');out['interface'][policy]={}
        for c in selected:
            if c not in d['checkpoints']['p1f']['classes']:continue
            z=out['interface'][policy][c]={}
            for n in ('p1f','beta'):
                x=d['checkpoints'][n]['classes'][c]
                z[n]={'histories':x['histories'],'recorded':x['recorded'],
                      'rec_head':x['rec_head'],'gen':x['gen'],'reliability':x['reliability']}
            z['paired_difference']=d['differences']['beta-p1f'][c]
    out['inputs_sha256']={str(p.relative_to(ROOT)):sha(p) for p in [B/'RESULTS.md',B/'PLAN.md',B/'readings_codex.py',B/'readings_summary.py',ROOT/'saccade/train.py']}
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print('saved',HERE/'audit.json',flush=True)


if __name__=='__main__': main()
