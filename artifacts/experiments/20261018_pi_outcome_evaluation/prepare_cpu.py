"""Episode-disjoint TRAIN head tapes and existing DEV fork identities; no fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,time
import numpy as np
import torch
from common import ROOT,HERE,OUT,POOL,LEDGER,OLD,load,save,write,sha,pins

def run():
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'data_complete.json').exists(),'complete data already exists; do not overwrite'
    ledger=[json.loads(x) for x in LEDGER.read_text().splitlines()]
    m=json.loads((POOL/'manifest.json').read_text());assert sha(LEDGER)==m['contract']['ledger_sha256']
    assert sha(POOL/'labels.pt')==m['labels_sha256'];labels=load(POOL/'labels.pt')
    tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(m['contract']['shape']))
    verified=json.loads((ROOT/'artifacts/eda/oracle_v1/generated_prefix/token_verification.json').read_text())
    stat=(POOL/'tokens.f16').stat();assert verified==dict(sha256=m['tokens_sha256'],size=stat.st_size,mtime_ns=stat.st_mtime_ns)
    audit=json.loads((ROOT/'artifacts/lewm_m4_canonical/raw/dataset_audit.json').read_text())
    allowed={e['id'] for e in audit['episodes'] if e['split']=='train' and e['uniform']}
    assert all(r['episode_id'] in allowed for r in ledger)
    fold=torch.tensor([int(hashlib.sha256((r['episode_id']+'/pi-outcome-v1').encode()).hexdigest(),16)%10 for r in ledger])
    g=torch.Generator().manual_seed(2026101807);parts=[];support={}
    for key,mask,n in [('FIT',fold<8,32768),('CAL',fold==8,4096),('AUDIT',fold==9,4096)]:
        rows=torch.where(mask)[0];terminal=rows[~labels['alive'][rows,63]]
        total=len(rows)*49;pdead=len(terminal)/total
        choose_dead=torch.rand(n,generator=g)<.2
        rr=rows[torch.randint(len(rows),(n,),generator=g)];ss=torch.randint(49,(n,),generator=g)
        rr[choose_dead]=terminal[torch.randint(len(terminal),(int(choose_dead.sum()),),generator=g)];ss[choose_dead]=48
        target=ss+15;dead=~labels['alive'][rr,target]
        assert torch.equal(dead,(~labels['alive'][rr,63])&(ss==48))
        weight=torch.where(dead,torch.tensor(1/(.8+.2/pdead)),torch.tensor(1/.8))
        L=torch.randint(8,16,(n,),generator=g)
        assert bool(labels['alive'][rr,target-1].all())
        parts.append(dict(split=key,row=rr,start=ss,length=L,weight=weight,
            dead=dead,reward=labels['reward_led'][rr,target],action=labels['actions'][rr,target-1]))
        support[key]=dict(draws=n,population_rows=len(rows),population_windows=total,terminal_target_windows=len(terminal),
            population_dead_share=pdead,sampled_dead=int(dead.sum()),episodes=len({ledger[int(r)]['episode_id'] for r in rr}),
            sum_weights=float(weight.sum()),effective_n=float(weight.sum().square()/weight.square().sum()),
            lengths={str(q):int((L==q).sum()) for q in range(8,16)})
    allx={k:torch.cat([p[k] for p in parts]) for k in ('row','start','length','weight','dead','reward','action')}
    allx['split']=sum(([p['split']]*len(p['row']) for p in parts),[])
    allx['episode_id']=[ledger[int(i)]['episode_id'] for i in allx['row']]
    sets={key:{e for e,s in zip(allx['episode_id'],allx['split']) if s==key} for key in support}
    assert not sets['FIT']&(sets['CAL']|sets['AUDIT']) and not sets['CAL']&sets['AUDIT']
    N=len(allx['row']);current=np.lib.format.open_memmap(OUT/'current.npy',mode='w+',dtype=np.float16,shape=(N,81,192))
    successor=np.lib.format.open_memmap(OUT/'successor.npy',mode='w+',dtype=np.float16,shape=(N,81,192))
    for i,(r,s) in enumerate(zip(allx['row'].tolist(),allx['start'].tolist())):
        current[i]=tokens[r,s+14];successor[i]=tokens[r,s+15]
    current.flush();successor.flush();del current,successor
    sources=pins([HERE/'PROTOCOL.md',HERE/'common.py',HERE/'prepare_cpu.py',LEDGER,POOL/'manifest.json',POOL/'labels.pt',
        ROOT/'artifacts/lewm_m4_canonical/raw/dataset_audit.json',ROOT/'artifacts/eda/oracle_v1/generated_prefix/token_verification.json'])
    save(OUT/'train_tape.pt',dict(**allx,support=support,source_sha256=sources,pool_tokens_declared_sha256=m['tokens_sha256']))
    old=load(OLD/'roots.pt');cached=load(OLD/'root_tokens.pt');assert cached['roots_sha256']==sha(OLD/'roots.pt')
    wanted={(r['seed'],r['step']):i for i,r in enumerate(old['rows'])};found=set();real=torch.empty(200,17,63,63,3,dtype=torch.uint8)
    dead0=torch.empty(200,17,16,dtype=torch.bool);visible=torch.empty(200,1534);archive_pins={}
    import dv16 as DV
    for p in sorted(DV.DEV.glob('seed-*.pt')):
        used=False
        for r in load(p):
            key=(int(r['seed']),int(r['step']))
            if key not in wanted:continue
            i=wanted[key];assert key not in found;found.add(key);used=True
            assert torch.equal(r['p_dead_by']['recorded'],old['Pfull'][i])
            real[i]=r['depth_frames'][:,0];dead0[i]=r['depth_dead'];visible[i]=r['visible']
        if used:archive_pins[str(p.relative_to(ROOT))]=sha(p)
    assert len(found)==200 and len(set(old['seeds'].tolist()))==143
    save(OUT/'dev.pt',dict(roots=old['rows'],tokens=cached['tokens'],P=old['Pfull'],dead_key0=dead0,
        real_h1_frames=real,visible=visible,seeds=old['seeds'],steps=old['steps'],source_sha256={**archive_pins,**pins([OLD/'roots.pt',OLD/'root_tokens.pt'])}))
    metadata=dict(complete=True,N=N,support=support,head_episode_splits_disjoint=True,all_fitting_episodes_world_TRAIN=True,
        DEV_roots=200,DEV_episodes=143,raw_cache_bytes=int(np.prod(m['contract']['shape'])*2),
        pool_tokens_fingerprint_reverified=True,world_heldout_DEV=True,head_AUDIT_is_world_TRAIN=True,
        source_sha256=sources,artifact_sha256=pins([OUT/'train_tape.pt',OUT/'dev.pt',OUT/'current.npy',OUT/'successor.npy']))
    write(OUT/'data_complete.json',metadata);print(json.dumps(metadata),flush=True)

if __name__=='__main__':run()
