"""Existing fit_dev histories only: add seven older frames, no new roots."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,torch
from common import *

def run():
    dev=load(OUT/'dev.pt');partition_path=ROOT/'artifacts/experiments/20260921_readout_ladder/evidence/root_partition.json'
    p=json.loads(partition_path.read_text());allowed=set(p['fit_dev']['seeds']);reserved=set(p['reserved_for_gate']['seeds'])
    assert set(dev['seeds'].tolist())<=allowed and not set(dev['seeds'].tolist())&reserved
    wanted={(r['seed'],r['step']):i for i,r in enumerate(dev['roots'])};found=set()
    older=torch.empty(200,7,63,63,3,dtype=torch.uint8);led=torch.empty(200,15,dtype=torch.int64);source={}
    store=Path(p['store'])
    for seed in sorted(set(dev['seeds'].tolist())):
        paths=list(store.glob(f'seed-{seed:06d}-r*.pt'));assert len(paths)==1;path=paths[0]
        source[str(path.relative_to(ROOT))]=sha(path)
        for row in load(path):
            key=(int(row['seed']),int(row['step']))
            if key not in wanted:continue
            i=wanted[key];assert key not in found;found.add(key)
            assert torch.equal(row['frames'][-8:],dev['roots'][i]['frames'])
            older[i]=row['frames'][-15:-8];led[i]=row['led_to_action'][-15:]
            assert torch.equal(led[i,-8:],dev['roots'][i]['led']) and (led[i,1:]<17).all()
    assert len(found)==200
    save(OUT/'context15.pt',dict(older_frames=older,led=led,source_sha256={**source,**pins([HERE/'context_cpu.py',HERE/'CONTEXT_AMENDMENT.md',OUT/'dev.pt',partition_path])}))
    write(OUT/'context15.json',dict(complete=True,roots=200,preserved_exact_last8=True,history_actions_exact=True,
        context_length=15,older_frames=7,source_sha256=pins([HERE/'context_cpu.py',HERE/'CONTEXT_AMENDMENT.md',OUT/'context15.pt'])))
    print(json.dumps(dict(complete=True,roots=200,context=15,last8_exact=True)),flush=True)

if __name__=='__main__':run()
