"""CONTROL_PLAN.md: pre-outcome cohorts to falsify a superficial readout repair."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json,time
from pathlib import Path
import numpy as np
import torch
import craftax.craftax_classic.constants as C
from saccade import model as M,train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
R=importlib.import_module('artifacts.experiments.20261101_regression_localization.refit_readout')
A=importlib.import_module('artifacts.experiments.20261101_regression_localization.analyze')
HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4);out=HERE/'controls';out.mkdir(exist_ok=True)
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200)
    so=np.r_[0,np.cumsum(L['ep_T']+1)];ao=np.r_[0,np.cumsum(L['ep_T'])]
    cl={k:[] for k in ('table_attempt','table_already','sleep_first','sleep_first_e8')}
    for e,n in enumerate(L['ep_T']):
        for t in range(8,int(n)+1):
            g=so[e]+t-1;act=L['t_action'][ao[e]+t-1]
            if act==C.Action.PLACE_TABLE.value:
                cl['table_attempt'].append((e,t))
                if L['s_ach'][g,C.Achievement.PLACE_TABLE.value]:cl['table_already'].append((e,t))
            if L['s_sleep'][g] and not L['s_ach'][g,C.Achievement.WAKE_UP.value]:
                cl['sleep_first'].append((e,t))
                if L['s_body'][g,3]>=8:cl['sleep_first_e8'].append((e,t))
    counts={k:len(v) for k,v in cl.items()};rng=np.random.default_rng(611130)
    cl={k:[v[i] for i in sorted(rng.choice(len(v),min(512,len(v)),replace=False))] for k,v in cl.items()}
    (out/'contexts.json').write_text(json.dumps(cl,indent=1));T.CLASSES=tuple(cl)
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    result={'plan_sha256':TR.file_sha256(HERE/'CONTROL_PLAN.md'),'script_sha256':TR.file_sha256(Path(__file__)),
            'draws':4,'available_contexts':counts,'models':{}}
    for w in ('p1f','beta'):
        model,cfg=T.AI.load(T.WORLDS[w]/'ckpt_10.pt');model.requires_grad_(False)
        result['models'][w]={}
        for policy in ('random','guided'):
            start=time.time();enc=S.encode(model,L,cfg,windows=T.PM.window_of_state(L,rules) if policy=='guided' else None)
            raw,checks=T.evaluate(model,cfg,enc,L,cl,4)
            dest=result['models'][w][policy]={'checks':checks,'heads':{}}
            for label in ('native','random_611120','random_611121','guided_611120','guided_611121'):
                if label=='native':head=model.outcome
                else:
                    ck=torch.load(HERE/f'readout/{w}_{label}.pt',weights_only=False,map_location='cuda')
                    head=M.Outcome(cfg).cuda();head.load_state_dict(ck['outcome']);head.eval().requires_grad_(False)
                current={}
                for name,z in raw.items():
                    q={k:v for k,v in z.items() if not k.startswith(('real_','gen_'))}
                    for source in ('real','gen'):
                        yy=R.predict(head,z[source+'_features'],z['reward'],cfg)
                        q.update({source+'_'+k:v for k,v in yy.items()})
                    current[name]=q
                p=out/f'{w}_{policy}_{label}.npz'
                np.savez_compressed(p,**{f'{c}__{k}':v for c,z in current.items() for k,v in z.items()})
                rr=A.read(p,4)
                dest['heads'][label]={c:{k:A.AN.estimate(v,z['ep']) for k,v in z.items()
                                        if k.startswith(('real_','gen_','truth_'))} for c,z in rr.items()}
                print(w,policy,label,{c:(round(z['truth_reward'].mean(),4),round(z['real_reward_pos'].mean(),4),
                          round(z['gen_reward_pos'].mean(),4)) for c,z in rr.items()},flush=True)
                if label!='native':del head,ck
            print('seconds',round(time.time()-start,1),flush=True)
            (out/'summary.json').write_text(json.dumps(result,indent=1))
            del enc,raw
        del model;torch.cuda.empty_cache()
    print('DONE',out,flush=True)


if __name__=='__main__':main()
