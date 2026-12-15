"""Fixed unselected TRAIN cohort; forward-only checkpoint cache, CPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from d4mj.config import load_recipe
from d4mj.data import load_episodes
from d4mj.lewm import LeWMEncoder
OUT=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    torch.set_num_threads(2)
    c=torch.load(ROOT/'artifacts/eda/spatial_bn_audit_v1/tokens_cache.pt',map_location='cpu',weights_only=False,mmap=True)['train']
    ids=c['episode'][:512:4]; ages=c['age'][:512:4].tolist()
    corpus=[e for p in ('artifacts/craftax_expert_store_v1','artifacts/craftax_support_v2') for e in load_episodes(ROOT/p,verify=False)]
    byid={e.episode_id:e for e in corpus}
    frames=torch.stack([byid[e].observations[t:t+4] for e,t in zip(ids,ages)])
    actions=torch.stack([byid[e].actions_taken[t:t+3] for e,t in zip(ids,ages)]).long()
    assert torch.equal(actions,c['actions'][:128])
    reward=torch.stack([byid[e].rewards[t:t+3] for e,t in zip(ids,ages)]).float()
    dh=torch.round((reward-torch.ceil(reward-.1-1e-6).clamp_min(0))/.1)
    health=torch.cat([torch.zeros(128,1),dh],1)
    rows=[json.loads(l) for l in (ROOT/'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl').read_text().splitlines()]
    valid=np.load(ROOT/'artifacts/eda/oracle_v1/layouts_valid.npy')
    L=np.load(ROOT/'artifacts/eda/oracle_v1/layouts.npy',mmap_mode='r')
    byep={}
    for i,r in enumerate(rows):
        if valid[i]:byep.setdefault(r['episode_id'],[]).append(i)
    labels=torch.zeros(128,4,63,4,dtype=torch.bool); lv=torch.zeros(128,4,dtype=torch.bool)
    for j,(e,t) in enumerate(zip(ids,ages)):
        for i in byep.get(e,[]):
            st=rows[i]['start']
            if st<=t and t+3<=st+63:
                labels[j]=torch.from_numpy(np.array(L[i,t-st:t-st+4])).bool();lv[j]=True;break
    m=frames.flatten(0,1)[:,:49].numpy().astype(np.int16)
    asleep=((np.abs(m[...,0]-m[...,1]).max((1,2))<=2)&((m[...,2]-m[...,0]).mean((1,2))>4)).reshape(128,4)
    out=dict(tokens={10000:c['tokens'][:512].reshape(128,4,81,192).clone()},actions=actions,
             layouts=labels,layouts_valid=lv,health=health,health_valid=torch.ones_like(health,dtype=torch.bool),
             asleep=torch.from_numpy(asleep),episode=ids,starts=ages,
             health_semantics='incoming health delta; frame0 dummy0, later native reward-derived delta; health_valid[:,0] false',
             checkpoint_paths={})
    out['health_valid'][:,0]=False
    config=load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    start=time.time()
    for step in (1000,2000,4000,10000):
        p=ROOT/f'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-{step:06d}.pt'
        out['checkpoint_paths'][step]=str(p)
        if step==10000:continue
        ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        enc=LeWMEncoder(config).eval().requires_grad_(False);enc.load_state_dict(ck['encoder'])
        tok=[]
        with torch.inference_mode():
            for i in range(0,512,16):tok.append(enc._hidden(frames.flatten(0,1)[i:i+16,None])[2].float())
        out['tokens'][step]=torch.cat(tok).reshape(128,4,81,192)
        print('cached',step,'seconds',round(time.time()-start,1),flush=True)
        del enc,ck
    torch.save(out,OUT/'objective_panel.pt')
    meta=dict(episodes=len(set(ids)),windows=128,exact_layout_windows=int(lv[:,0].sum()),
              health_drops=int((dh<0).sum()),sleep_action=int((actions==6).sum()),
              checkpoint_sha256={str(k):sha(v) for k,v in out['checkpoint_paths'].items()},
              source_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__)},
              frame_stage='pre-projector last hidden ViT patch tokens, no additional LN',
              CPU=True,new_frame_encodes=1536,elapsed_s=time.time()-start)
    (OUT/'objective_panel_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)

if __name__=='__main__':main()
