"""Pair all rollout draws, resampling independent episode roots, with temporal breakdowns."""
import json
import numpy as np
from .train_arm import OUT


def compare(path, reference):
    with np.load(path) as a, np.load(reference) as b:
        for key in ('episodes','actual_end','warm'):
            np.testing.assert_array_equal(a[key], b[key])
        n=len(a['episodes']);rng=np.random.default_rng(33587);boots=rng.integers(n,size=(5000,n))
        report={}
        for arm in ('fixed','own'):
            result={}
            for name in ('rgb','ref','reward','cont','end_draw'):
                x,y=(np.array([z[f'{arm}_{draw}_{name}'] for draw in range(4)]).astype(float) for z in (a,b))
                if name in ('reward','cont'):x,y=-x,-y
                bins={}
                for stage,i,j in (('first',0,1),('early',0,8),('middle',8,16),('late',16,32),('full',0,32)):
                    xx=x[:,:,i:j].mean((0,2));yy=y[:,:,i:j].mean((0,2))
                    if name=='end_draw':
                        res=100*(xx-yy);v=res.mean();boot=res[boots].mean(1)
                    else:
                        v=100*(xx.mean()/yy.mean()-1);boot=100*(xx[boots].mean(1)/yy[boots].mean(1)-1)
                    bins[stage]=dict(delta=float(v),ci=np.quantile(boot,[.025,.975]).tolist(),a=float(xx.mean()),b=float(yy.mean()))
                result[name]=bins
            report[arm]=result
        report['paths_ending_early']={}
        for name,z in [('candidate',a),('ridge',b)]:
            draws=np.stack([z[f'own_{draw}_end_draw'] for draw in range(4)])
            report['paths_ending_early'][name]=int((draws.astype(bool)&~z['actual_end'][None]).any(-1).sum())
        report.update(episodes=n,draws=4,horizon=32,observed_ending_episodes=int(a['actual_end'].any(-1).sum()))
        return report

def main():
    folder=OUT/'dreams';out={}
    for file in sorted(folder.glob('*.npz')):
        mode,seed=file.stem.rsplit('_',1);ref=folder/f'ridge_{seed}.npz'
        if mode=='ridge' or not ref.exists():continue
        row=compare(file,ref);out[file.stem]=row
        print(file.stem,*[row[k]['rgb']['full'] for k in ('fixed','own')],flush=True)
    (OUT/'dreams.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
