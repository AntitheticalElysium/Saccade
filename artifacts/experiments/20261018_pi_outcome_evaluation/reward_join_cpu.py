"""Join only already-open fit_dev broad forks for the exact200 DV16 roots."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,torch
from common import *

def run():
    torch.set_num_threads(4);dev=load(OUT/'dev.pt');partition_path=ROOT/'artifacts/experiments/20260921_readout_ladder/evidence/root_partition.json'
    partition=json.loads(partition_path.read_text());allowed=set(partition['fit_dev']['seeds']);reserved=set(partition['reserved_for_gate']['seeds'])
    seeds=set(dev['seeds'].tolist());assert seeds<=allowed and not seeds&reserved
    store=Path(partition['store']);assert store==ROOT/'artifacts/eda/broad_forks_v2'
    wanted={(r['seed'],r['step']):i for i,r in enumerate(dev['roots'])};frames=torch.empty(200,17,63,63,3,dtype=torch.uint8)
    rewards=torch.empty(200,17);dead=torch.empty(200,17,dtype=torch.bool);dh=torch.empty(200,17);achievement=torch.empty(200,17)
    found=set();sources={};drift=[]
    for seed in sorted(seeds):
        paths=list(store.glob(f'seed-{seed:06d}-r*.pt'));assert len(paths)==1
        path=paths[0];sources[str(path.relative_to(ROOT))]=sha(path)
        for row in load(path):
            key=(int(row['seed']),int(row['step']))
            if key not in wanted:continue
            i=wanted[key];assert key not in found;found.add(key);r=dev['roots'][i]
            error=int((row['frames'][-8:].int()-r['frames'].int()).abs().max());assert error<=1,(key,error)
            assert torch.equal(row['led_to_action'][-8:],r['led'])
            drift.append(error);frames[i]=row['successors'];rewards[i]=row['reward'];dead[i]=row['terminated']
            dh[i]=row['health_delta'];achievement[i]=row['achievement_delta'].float()
            assert torch.allclose(row['reward'],row['achievement_delta'].float()+.1*row['health_delta'],atol=1e-6,rtol=0)
    assert len(found)==200
    source={**sources,**pins([HERE/'reward_join_cpu.py',HERE/'REWARD_AMENDMENT.md',HERE/'common.py',OUT/'dev.pt',partition_path])}
    save(OUT/'reward_dev.pt',dict(frames=frames,reward=rewards,terminated=dead,health_delta=dh,achievement_delta=achievement,
        roots=list(wanted),source_sha256=source))
    write(OUT/'reward_join.json',dict(complete=True,roots=200,episodes=143,max_context_pixel_drift=max(drift),
        contexts_bit_equal=sum(e==0 for e in drift),past_actions_exact=True,only_existing_fit_dev=True,
        reward_is_achievement_plus_point1_health_verified=True,source_sha256=source,reward_dev_sha256=sha(OUT/'reward_dev.pt')))
    print(json.dumps(dict(complete=True,roots=200,max_pixel_drift=max(drift),contexts_exact=sum(e==0 for e in drift))),flush=True)

if __name__=='__main__':run()
