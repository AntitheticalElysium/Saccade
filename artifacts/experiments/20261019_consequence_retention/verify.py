"""Independent invariants, training pins and episode-intersection check."""
import hashlib,importlib,json
from pathlib import Path
import numpy as np
import torch
from study import HERE,sha,write,SEEDS
from target_learnability import QueryModel
from continuous_controls import Model

def verify():
    torch.set_num_threads(2)
    files=list(HERE.glob('runs*/**/identity.json'))+list(HERE.glob('query_runs/**/identity.json'))+list(HERE.glob('continuous_runs/**/identity.json'))
    accepted=[];elapsed=[];initial={}
    for f in files:
        d=json.loads(f.read_text());pins=d.get('pins',d.get('source_data_sha256'))
        for name,h in pins.items():assert sha(HERE/name)==h,name
        complete=json.loads((f.parent/'complete.json').read_text())
        ck=f.parent/('latest.pt' if (f.parent/'latest.pt').exists() else 'step4000.pt')
        assert sha(ck)==complete['checkpoint_sha256']
        state=torch.load(ck,weights_only=False,map_location='cpu');assert state['step']==4000
        assert 'optimizer' in state and 'numpy_rng' in state and 'torch_rng' in state
        assert all(float(v['step'])==4000 for v in state['optimizer']['state'].values() if 'step' in v)
        if f.parent.parent.name=='continuous_runs':initial.setdefault(d['seed'],set()).add(d['initial_sha256'])
        accepted.append(str(f.parent.relative_to(HERE)));elapsed.append(complete['elapsed'])
    assert all(len(v)==1 for v in initial.values())
    histories={};counts={}
    for split in ('train','cal','dev','test16','test32'):
        data=np.load(HERE/f'data/{split}_observations.npz');audit=np.load(HERE/f'data/{split}_audit.npz')
        x=data['x'];assert np.all(x[:,0,0]==1) and np.all(x[:,1:,0]==0)
        assert np.array_equal(x[:,0,1],audit['s']) and np.all(x[:,1:,1]==0)
        assert np.all(x[:,:,2:4]==audit['nuisance'][:,None,:])
        ss=set(hashlib.blake2b(row.tobytes(),digest_size=16).digest() for row in x)
        assert len(ss)==len(x);histories[split]=ss
        counts[split]=dict(episodes=len(x),rare_states=int(audit['s'].sum()),
            action0=int((data['action']==0).sum()),unique_full_histories=len(ss))
    overlap={}
    keys=list(histories)
    for i,a in enumerate(keys):
        for b in keys[:i]:overlap[f'{b}/{a}']=len(histories[a]&histories[b])
    assert max(overlap.values())==0
    for s in SEEDS:
        torch.manual_seed(s);a=QueryModel(True)
        torch.manual_seed(s);b=Model()
        for key,value in a.state_dict().items():assert torch.equal(value,b.state_dict()[key]),key
        assert not any(isinstance(mod,nn) for mod in b.modules() for nn in (torch.nn.BatchNorm1d,torch.nn.LayerNorm))
    # Independent gradient-routing check: a head fit with detached features cannot train the encoder.
    m=Model();x=torch.tensor(np.load(HERE/'data/train_observations.npz')['x'][:16],dtype=torch.float32)
    h=m.encode(x);m.query(h.detach()).sum().backward()
    assert all(p.grad is None for p in m.frame.parameters())
    artifacts={f.name:sha(f) for f in HERE.glob('*.json') if f.name!='integrity.json'}
    sources={str(f.relative_to(HERE)):sha(f) for pattern in ('*.py','*.md','*.png','*.pdf') for f in HERE.glob(pattern)}
    root=HERE.parents[2]
    external={str(f.relative_to(root)):sha(f) for f in (
        root/'d4mj/lewm.py',root/'d4mj/train.py',root/'d4mj/lewm_config.py',
        root/'artifacts/experiments/WHITEBOARD.md',root/'artifacts/experiments/NOTEBOOK.md')}
    out=dict(complete=True,completed_fixed_fits=len(accepted),all_registered_optimizer_steps_4000=True,
       checkpoint_optimizer_RNG_and_source_data_pins_verified=True,independent_rng_and_no_identical_histories=True,
       matched_continuous_initialization=True,no_BN_or_LN=True,detached_reader_does_not_train_encoder=True,
       fits=accepted,split_counts=counts,history_intersections=overlap,
       sum_individual_fit_wall_seconds=sum(elapsed),sources=sources,external_documents=external,artifacts=artifacts)
    write(HERE/'integrity.json',out)
    print(json.dumps({k:v for k,v in out.items() if k not in ('sources','artifacts','fits','history_intersections')}),flush=True)

if __name__=='__main__':verify()
