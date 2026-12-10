"""Uniform paired episode bootstrap and fair Brier corrections on saved native output arrays."""
import importlib,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
AN=importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.analyze')


def read(p,draws):
    f=np.load(p);out={}
    for cl in sorted({k.split('__')[0] for k in f.files}):
        z={k.split('__',1)[1]:f[k] for k in f.files if k.startswith(cl+'__')}
        n=len(z['episode'])//draws
        d={'ep':z['episode'].reshape(n,draws)[:,0],'t':z['t'].reshape(n,draws)[:,0],
           'truth_reward':(z['reward']>.5).reshape(n,draws)[:,0].astype(float),
           'truth_death':z['death'].reshape(n,draws)[:,0].astype(float)}
        for k,v in z.items():
            if k.startswith(('real_','gen_')) and not k.endswith('features'):
                d[k]=v.reshape(n,draws).mean(1)
        for typ in ('real','gen'):
            for event,field in [('reward','reward_pos'),('death','death_joint')]:
                ps=z[typ+'_'+field].reshape(n,draws)
                plug=(ps.mean(1)-d['truth_'+event])**2
                d[typ+'_'+event+'_brier_plugin']=plug
                d[typ+'_'+event+'_brier_fair']=plug-ps.var(1,ddof=1)/draws
        out[cl]=d
    return out


def compare(a,b):
    out={}
    for cl in a.keys()&b.keys():
        x,y=a[cl],b[cl]
        assert np.array_equal(x['ep'],y['ep']) and np.array_equal(x['t'],y['t'])
        out[cl]={k:AN.estimate(y[k]-x[k],x['ep']) for k in x.keys()&y.keys()
                 if k.startswith(('real_','gen_'))}
    return out


def main():
    out={'scope':'Intervals over episodes/draws conditional on saved trained worlds, not world-seed generalization.',
         'timeline':{},'solver':{},'readout':{}}
    for pol in ('random','guided'):
        cache={p.stem.removesuffix('_'+pol):read(p,2) for p in (HERE/'timeline').glob('*_'+pol+'.npz')}
        z=out['timeline'][pol]={}
        for world,ks in [('p1f',(1,3,5,10)),('beta',(1,3,5,10)),('original',(1,5,10))]:
            for a,b in zip(ks,ks[1:]):z[f'{world}{b:02d}-{a:02d}']=compare(cache[f'{world}{a:02d}'],cache[f'{world}{b:02d}'])
        for k in (1,3,5,10):z[f'beta-p1f_{k:02d}']=compare(cache[f'p1f{k:02d}'],cache[f'beta{k:02d}'])
        for world in ('p1f','beta','original'):
            files={p.stem.split('_')[-1]:p for p in (HERE/'solver').glob(f'{world}_{pol}_*.npz')}
            if 'e3c1' not in files:continue
            base=read(files['e3c1'],4)
            zz=out['solver'].setdefault(world,{})[pol]={}
            for alg,p in files.items():
                current=read(p,4)
                zz[alg]={'delta_vs_production':compare(base,current),
                         'absolute':{cl:{k:AN.estimate(v,x['ep']) for k,v in x.items() if k.startswith(('real_','gen_'))}
                                     for cl,x in current.items()}}
    for world in ('p1f','beta'):
        zz=out['readout'].setdefault(world,{})
        for pol in ('random','guided'):
            basep=HERE/f'readout/{world}_native_{pol}.npz'
            if not basep.exists():continue
            base=read(basep,2);zz[pol]={}
            for p in (HERE/'readout').glob(f'{world}_*_{pol}.npz'):
                tag=p.stem[len(world)+1:-len(pol)-1]
                zz[pol][tag]=compare(base,read(p,2))
    (HERE/'paired_analysis.json').write_text(json.dumps(out,indent=1)+'\n')
    print('saved',HERE/'paired_analysis.json',flush=True)


if __name__=='__main__':main()
