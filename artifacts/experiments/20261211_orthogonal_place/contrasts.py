"""Direct paired comparisons for code geometry, adaptive assignment and crossed readers."""
import json
from .report import pairs
from .train_arm import OUT

def main():
    spec=[]
    for name in ('replicate','load'):
        for a,b in [('mub_min','mub'),('mub_min','balanced_min'),('mub_min','orthogonal'),('mub_task','mub_min'),
                    ('balanced_task','balanced_min'),('mub','flipped'),('mub_ridge','flipped_ridge'),
                    ('mub_ridge','balanced_ridge'),('mub_ridge','learned_ridge')]:
            spec.append((a,b,0,name))
    for seed in (73034,94673):
        for name in ('replicate','load','ordinary','changes','replicate_drift'):
            for a,b in [('mub_min','orthogonal'),('mub_min','balanced_min'),('orthogonal-on-ridge','ridge'),('orthogonal','ridge-on-orthogonal')]:
                spec.append((a,b,seed,name))
    report={}
    for a,b,seed,name in spec:
        folder=OUT/'eval';x=folder/f'{a}_{seed}_{name}.npz';y=folder/f'{b}_{seed}_{name}.npz'
        if x.exists() and y.exists():
            groups=pairs(x,y,name)
            report[f'{a} vs {b}_{seed}_{name}']={k:groups[k] for k in ('archive','changed','all') if k in groups}
    (OUT/'contrasts.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
