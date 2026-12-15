"""Average matched sampler draws before resampling independent episodes."""
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).parent/'run'


def main():
    summary={}
    for panel in ('ordinary','confirmation'):
        files=sorted(OUT.glob(f'dream_stable-direct_{panel}*.json'))
        if not files:continue
        runs=[json.loads(p.read_text()) for p in files];eps=runs[0]['episodes']
        assert all(r['episodes']==eps for r in runs)
        extra=OUT/'dream_extra_draws.npz'
        if panel=='confirmation' and extra.exists():
            with np.load(extra) as more:
                assert more['episodes'].tolist()==eps
                for draw in range(2,8):
                    raw={k:{m:more[f'{draw}_{k}_{m}'] for m in ('latent','reward','pixels')} for k in ('ridge','packed')}
                    runs.append(dict(draw=draw,raw=raw,episodes=eps))
        ids=np.random.default_rng(63095).integers(len(eps),size=(6000,len(eps)))
        out={}
        for measure in ('latent','pixels','reward'):
            arms=[np.mean([r['raw'][key][measure] for r in runs],axis=0) for key in ('ridge','packed')]
            fx=(lambda x,y:y-x) if measure=='reward' else (lambda x,y:100*(y/x-1))
            out[measure]={}
            for i,j in ((0,1),(0,8),(8,16),(16,32),(0,32)):
                x,y=(v[:,i:j].mean(1) for v in arms)
                boot=fx(x[ids].mean(1),y[ids].mean(1))
                out[measure][f'{i+1}-{j}']=dict(ridge=float(x.mean()),table=float(y.mean()),delta=float(fx(x.mean(),y.mean())),
                            ci=np.quantile(boot,[.025,.975]).tolist(),
                            n_improved=int(np.sum(y>x if measure=='reward' else y<x)),
                            leave_one_out=[float(fn(fx((x.sum()-x)/(len(eps)-1),(y.sum()-y)/(len(eps)-1)))) for fn in (np.min,np.max)])
        summary[panel]=dict(episodes=len(eps),draws=len(runs),outcomes=out)
    (OUT/'dream_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for k,d in summary.items():print(k,d['episodes'],d['draws'],{m:[round(v['1-32']['delta'],4),np.round(v['1-32']['ci'],4).tolist()] for m,v in d['outcomes'].items()})
if __name__=='__main__':main()
