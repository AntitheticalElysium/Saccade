"""SAMPLER_PLAN.md: native full outcome-chain readings under a fixed steps/churn factorial."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import argparse, copy, importlib, json, time
from pathlib import Path
import numpy as np
import torch
from saccade import train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
HERE=Path(__file__).resolve().parent
ALGS={'e3c1':(3,1),'e3c0':(3,0),'e8c1':(8,1),'e8c0':(8,0),'e32c1':(32,1)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--only')
    args=p.parse_args();torch.set_num_threads(4)
    out=HERE/('solver_smoke' if args.smoke else 'solver');out.mkdir(exist_ok=True)
    inp=HERE/('smoke' if args.smoke else 'timeline')
    classes={c:[tuple(r) for r in rr] for c,rr in json.loads((inp/'contexts.json').read_text()).items()}
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),12 if args.smoke else 200)
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    algs={k:ALGS[k] for k in ('e3c1','e8c0')} if args.smoke else ALGS
    worlds=['p1f','beta','original'] if not args.only else args.only.split(',')
    result={'plan_sha256':TR.file_sha256(HERE/'SAMPLER_PLAN.md'),
            'script_sha256':TR.file_sha256(Path(__file__)),'trace_sha256':TR.file_sha256(Path(T.__file__)),
            'models':{},'algorithms':algs,'draws':2 if args.smoke else 4,
            'contexts_sha256':TR.file_sha256(inp/'contexts.json')}
    for w in worlds:
        path=T.WORLDS[w]/'ckpt_10.pt';model,cfg=T.AI.load(path)
        z=result['models'][w]={'path':str(path),'sha256':TR.file_sha256(path),'policies':{}}
        for policy in ('random','guided'):
            enc=S.encode(model,L,cfg,windows=T.PM.window_of_state(L,rules) if policy=='guided' else None)
            z['policies'][policy]={}
            for alg,(steps,churn) in algs.items():
                c=copy.deepcopy(cfg);c['edm']['sampler']['steps']=steps;c['edm']['sampler']['s_churn']=churn
                torch.cuda.reset_peak_memory_stats();start=time.time()
                raw,checks=T.evaluate(model,c,enc,L,classes,result['draws'])
                np.savez_compressed(out/f'{w}_{policy}_{alg}.npz',**{f'{cl}__{key}':v for cl,x in raw.items()
                                  for key,v in x.items() if not key.endswith('features')})
                z['policies'][policy][alg]={'classes':T.summarise(raw,result['draws']),'checks':checks,
                    'seconds':time.time()-start,'peak_gib':torch.cuda.max_memory_allocated()/2**30}
                print(w,policy,alg,'seconds',round(time.time()-start,1),flush=True)
                for cl in ('random','risky','ach_PLACE_TABLE','ach_WAKE_UP','ach_DEFEAT_ZOMBIE'):
                    if cl not in raw:continue
                    v=z['policies'][policy][alg]['classes'][cl]
                    print(cl,{k:round(v[k]['est'],4) for k in ('gen_reward_pos','gen_death_joint','gen_reward_brier','gen_death_brier')},flush=True)
                (out/'summary.json').write_text(json.dumps(result,indent=1))
                del raw
            del enc
        del model;torch.cuda.empty_cache()
    print('DONE',out,flush=True)


if __name__=='__main__':main()
