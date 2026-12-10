"""Metadata-only exposure audit A; one CPU thread, no image/model/simulator calls.

Reconstruct JointSampler draws, read native TRAIN actions/rewards/termination,
join existing exact long-pool mob occupancy and explicitly learned sleep masks,
and compare historical D samplers on common native-transition support.
"""
import collections
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1'
CAN=ROOT/'artifacts/lewm_m4_canonical/raw'
LONG=ROOT/'artifacts/eda/levers_mamba_long_pools_v1/raw'
ORACLE=ROOT/'artifacts/eda/oracle_v1'
LEDGER=ROOT/'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'


def load(p):
    return torch.load(p,weights_only=False,mmap=True,map_location='cpu')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def atom(name,d):
    p=OUT/name
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=1)+'\n');tmp.replace(p)


def dh_from_reward(r):
    r=np.asarray(r,dtype=np.float64)
    ach=np.maximum(np.ceil(r-.1-1e-6),0)
    return np.rint((r-ach)/.1).astype(np.int8)


def weighted_profile(weights,scope,epindex,act,dh,death,mobknown,mob,sleep):
    ix=np.flatnonzero((weights>0)&scope)
    w=weights[ix].astype(np.float64);den=float(w.sum())
    def n(mask):return float(w[mask].sum())
    def rat(v,d):return v/d if d else None
    z=dict(target_occurrences=den,distinct_native_transitions=len(ix),
           distinct_episodes=len(np.unique(epindex[ix])),
           health_drop=n(dh[ix]<0),health_drop_at_least2=n(dh[ix]<=-2),
           nonterminal_health_drop=n((dh[ix]<0)&~death[ix]),
           terminal_health_drop=n((dh[ix]<0)&death[ix]),
           recovery=n(dh[ix]>0),terminal_successor=n(death[ix]),
           action_DO5=n(act[ix]==5),action_SLEEP6=n(act[ix]==6),
           health_delta_histogram={str(k):n(dh[ix]==k) for k in range(-9,2)})
    z['health_drop_rate']=rat(z['health_drop'],den)
    z['nonterminal_health_drop_rate']=rat(z['nonterminal_health_drop'],den)
    z['terminal_successor_rate']=rat(z['terminal_successor'],den)
    z['action_DO5_rate']=rat(z['action_DO5'],den);z['action_SLEEP6_rate']=rat(z['action_SLEEP6'],den)
    known=mobknown[ix];md=n(known)
    mz=dict(known_target_occurrences=md,coverage_fraction=rat(md,den),
            distinct_native_transitions=int(known.sum()),
            distinct_episodes=len(np.unique(epindex[ix[known]])))
    for j,nm in enumerate(('zombie','cow','skeleton','arrow')):
        cur=known&(mob[ix,j]>0);nxt=known&(mob[ix,4+j]>0)
        mz[nm+'_current_present']=n(cur);mz[nm+'_next_present']=n(nxt)
        mz[nm+'_current_rate_conditional_known']=rat(n(cur),md)
        mz[nm+'_next_rate_conditional_known']=rat(n(nxt),md)
    mz['zombie_current_adjacent']=n(known&(mob[ix,8]>0))
    mz['zombie_next_adjacent']=n(known&(mob[ix,9]>0))
    mz['screen_mob_layout_changes']=n(known&(mob[ix,10]>0))
    mz['health_drop_and_adjacent_zombie']=n(known&(mob[ix,8]>0)&(dh[ix]<0))
    mz['SLEEP_action_and_adjacent_zombie']=n(known&(mob[ix,8]>0)&(act[ix]==6))
    z['exact_mob_partial_coverage']=mz
    sk=sleep[ix]>=0;sd=n(sk)
    z['learned_reader_sleep_partial_coverage']=dict(
        known_target_occurrences=sd,coverage_fraction=rat(sd,den),
        asleep_current=n(sk&(sleep[ix]==1)),
        asleep_rate_conditional_known=rat(n(sk&(sleep[ix]==1)),sd),
        asleep_and_health_drop=n(sk&(sleep[ix]==1)&(dh[ix]<0)),
        awake_current_requested_SLEEP=n(sk&(sleep[ix]==0)&(act[ix]==6)),
        note='Saved sleep_incidence learned-reader labels; neither direct simulator flags nor a new pixel classification. Conflicting duplicate labels excluded.')
    event_masks=dict(health_drop=dh[ix]<0,nonterminal_health_drop=(dh[ix]<0)&~death[ix],
        terminal_successor=death[ix],requested_DO5=act[ix]==5,requested_SLEEP6=act[ix]==6,
        exact_current_zombie=known&(mob[ix,0]>0),exact_next_zombie=known&(mob[ix,4]>0),
        exact_current_adjacent_zombie=known&(mob[ix,8]>0),reader_asleep=sk&(sleep[ix]==1))
    z['independent_event_support']={name:dict(distinct_native_transitions=int(m.sum()),
        distinct_episodes=len(np.unique(epindex[ix[m]]))) for name,m in event_masks.items()}
    z['exact_attack_readiness']='unknown; no native TRAIN attack cooldown stored'
    return z


def main():
    began=time.time();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    contract=json.loads((CAN/'dataset.json').read_text())['contract']
    eps=[r for r in contract['audit']['episodes'] if r['split']=='train' and r['uniform'] and r['steps']>=3]
    eid_to_i={r['id']:i for i,r in enumerate(eps)}
    lengths=np.array([r['steps'] for r in eps],dtype=np.int64)
    off=np.r_[0,lengths.cumsum()];N=int(off[-1]);E=len(eps)
    epindex=np.repeat(np.arange(E,dtype=np.int32),lengths)
    local_t=np.arange(N)-off[epindex]
    act=np.full(N,255,dtype=np.uint8);dh=np.full(N,127,dtype=np.int8);death=np.zeros(N,bool)
    # Only scalar action/reward/termination storage is accessed; observations stay mmap-unread.
    metadata_shards=0
    for s in contract['sources']:
        store=ROOT/s['path'];manifest=json.loads((store/'manifest.json').read_text())
        assert sha(store/'manifest.json')==s['sha256']
        for shard in manifest['shards']:
            payload=load(store/shard['file']);metadata_shards+=1
            for f in payload['episodes']:
                if f['episode_id'] not in eid_to_i:continue
                i=eid_to_i[f['episode_id']];sl=slice(off[i],off[i+1]);assert f['split']=='train'
                a=f['actions_taken'].numpy();r=f['rewards'].numpy();term=f['terminated'].numpy()
                assert len(a)==lengths[i] and np.all(act[sl]==255)
                act[sl]=a;dh[sl]=dh_from_reward(r);death[sl]=term
            del payload
    assert np.all(act<17) and np.all((dh>=-9)&(dh<=1))
    print(json.dumps(dict(stage='native_action_reward_metadata_loaded',episodes=E,transitions=N,shards=metadata_shards,seconds=round(time.time()-began,2))),flush=True)
    ledger=[json.loads(l) for l in LEDGER.read_text().splitlines()]
    lp=load(LONG/'labels.pt')
    long_ei=np.array([eid_to_i[r['episode_id']] for r in ledger],dtype=np.int32)
    long_start=np.array([r['start'] for r in ledger],dtype=np.int64)
    long_gid=off[long_ei,None]+long_start[:,None]+np.arange(63)[None]
    assert np.array_equal(act[long_gid],lp['actions'].numpy())
    assert np.array_equal(dh[long_gid],dh_from_reward(lp['reward_led'][:,1:].numpy()))
    valid=np.load(ORACLE/'layouts_valid.npy');layouts=np.load(ORACLE/'layouts.npy',mmap_mode='r')
    vg=long_gid[valid].reshape(-1)
    features=[]
    for start in range(0,len(ledger),256):
        rows=np.arange(start,min(start+256,len(ledger)));rows=rows[valid[rows]]
        if not len(rows):continue
        z=np.asarray(layouts[rows]);counts=z.sum(2,dtype=np.int16)
        f=np.concatenate((counts[:,:-1],counts[:,1:],z[:,:-1,[22,30,32,40],0].sum(2,dtype=np.int16)[...,None],
            z[:,1:,[22,30,32,40],0].sum(2,dtype=np.int16)[...,None],
            (z[:,1:]!=z[:,:-1]).any((2,3))[...,None]),axis=-1)
        features.append(f.reshape(-1,11))
    feat=np.concatenate(features);u,first,inv=np.unique(vg,return_index=True,return_inverse=True)
    assert np.array_equal(feat,feat[first][inv]),'overlapping exact mob labels conflict'
    mobknown=np.zeros(N,bool);mobknown[u]=True;mob=np.zeros((N,11),dtype=np.int16);mob[u]=feat[first]
    sleep=np.full(N,-1,dtype=np.int8)
    masks=load(ROOT/'artifacts/eda/whiteboard/sleep_incidence_masks.pt')
    sg=long_gid.reshape(-1);sv=masks['asleep'][:,:-1].numpy().reshape(-1).astype(np.int8)
    su,sf,si=np.unique(sg,return_index=True,return_inverse=True)
    lo=np.full(len(su),2,np.int8);hi=np.full(len(su),-1,np.int8)
    np.minimum.at(lo,si,sv);np.maximum.at(hi,si,sv)
    consistent=lo==hi;sleep[su[consistent]]=lo[consistent]
    del features,feat,inv,vg,layouts,masks,sv,si
    # D6 training rows, after its declared 2,048-main-window holdout.
    short=load(ROOT/'artifacts/eda/spatial_pool_v1/pool.pt')
    main=torch.where(~short['terminal'])[0]
    held=main[torch.randperm(len(main),generator=torch.Generator().manual_seed(1))[:2048]]
    d6rows=torch.cat([main[~torch.isin(main,held)],torch.where(short['terminal'])[0]]).numpy()
    ids=short['ids'];short_gid=np.array([off[eid_to_i[e]]+int(st)+np.arange(5) for e,st in ids],dtype=np.int64)
    assert np.array_equal(act[short_gid],short['actions'].numpy())
    assert np.array_equal(dh[short_gid],short['dh'].numpy())
    d6support=np.zeros(N,bool);d6support[short_gid[d6rows].reshape(-1)]=True
    common=d6support&mobknown&(local_t>=1)
    allscope=np.ones(N,bool)
    profile=lambda w,scope=allscope:weighted_profile(w,scope,epindex,act,dh,death,mobknown,mob,sleep)
    coverage=dict(native_train_episodes=E,native_train_transitions=N,
        exact_mob_known_transitions=int(mobknown.sum()),exact_mob_known_episodes=len(np.unique(epindex[mobknown])),
        exact_mob_source_valid_rows=int(valid.sum()),exact_mob_overlap_occurrences=int(valid.sum()*63-len(u)),
        sleep_reader_known_transitions=int((sleep>=0).sum()),sleep_reader_conflicting_transition_ids=int((~consistent).sum()),
        common_D6_D16_Joint_transition_ids=int(common.sum()),common_episodes=len(np.unique(epindex[common])),
        common_definition='Native transition pairs present in D6 training candidate rows and exact D16 long-layout support, with t>=1 so Joint patch targets can sample them. Histories are not matched; sampler multiplicity remains different.',
        health_labels='Validated reward decomposition from native TRAIN rewards; not learned HUD labels and not zombie-attack attribution.',
        sleep_labels='Previously saved sleep_incidence learned-reader labels; no new image reads.',
        images_accessed=0,threads=1)
    atom('exposure_coverage.json',coverage)
    # Population weighting: expected target occurrences per sampled window.
    jw=((local_t>=1)&(local_t<=lengths[epindex]-2)).astype(float)+((local_t>=2)&(local_t<=lengths[epindex]-1)).astype(float)
    jw/=float((lengths-2).sum())
    d6w=np.bincount(short_gid[d6rows].reshape(-1),minlength=N).astype(float)/len(d6rows)
    pterm=8071/(24576-2048+8071)
    mainlong=np.flatnonzero(~lp['terminal'].numpy());termlong=np.flatnonzero(lp['terminal'].numpy())
    multiplicity=np.array([sum(s<=t<s+15 for s in range(49)) for t in range(63)],dtype=float)
    d16w=np.zeros(N,dtype=float)
    np.add.at(d16w,long_gid[mainlong].reshape(-1),np.tile((1-pterm)*multiplicity/(49*len(mainlong)),len(mainlong)))
    np.add.at(d16w,long_gid[termlong,48:63].reshape(-1),pterm/len(termlong))
    assert abs(jw.sum()-2)<1e-10 and abs(d6w.sum()-5)<1e-10 and abs(d16w.sum()-15)<1e-10
    # A terminal long-pool row is sampled only at start48 by D16, so earlier
    # labels in such a row do not by themselves establish D16 sampler support.
    common &= (jw>0)&(d6w>0)&(d16w>0)
    coverage.update(common_D6_D16_Joint_transition_ids=int(common.sum()),
        common_episodes=len(np.unique(epindex[common])),
        common_definition='Exact-mob-labeled native transition pairs with strictly positive target-inclusion probability under all three samplers. D16 terminal rows contribute only their last15 transitions. Histories and multiplicity remain different.')
    atom('exposure_coverage.json',coverage)
    atom('exposure_sampler_populations.json',dict(
        weighting='Expected target occurrences per one sampled window; fractional counts. Conditional event rates are restricted to the named support, never extrapolated.',
        Joint=profile(jw),D6=profile(d6w),D16=profile(d16w),
        common_support={k:profile(v,common) for k,v in (('Joint',jw),('D6',d6w),('D16',d16w))},
        common_support_unweighted_distinct_pairs=profile(common.astype(float))))
    # JointSampler draws use one independent randint per sampled episode.
    counts=torch.tensor(lengths-2,dtype=torch.float64)
    joint={}
    for seed in (20260731,20260732):
        g=torch.Generator().manual_seed(seed+1);cum=np.zeros(N,np.int64);prefix={};batchids=[]
        positions=[]
        for update in range(1,10001):
            selected=torch.multinomial(counts,128,replacement=True,generator=g).tolist()
            starts=np.array([int(torch.randint(int(lengths[i]-2),(),generator=g)) for i in selected])
            base=off[np.array(selected)]+starts
            positions.append(np.stack((base+1,base+2),1).reshape(-1))
            if update==1:
                batchids=[[eps[i]['id'],int(st)] for i,st in zip(selected,starts)]
                labels=[]
                for ei,st,b in zip(selected,starts,base):
                    scored=[]
                    for dt in (1,2):
                        q=int(b+dt)
                        scored.append(dict(absolute_t=int(st+dt),requested_action=int(act[q]),
                            health_delta=int(dh[q]),terminal_successor=bool(death[q]),
                            exact_mob_known=bool(mobknown[q]),
                            current_zombie_count=int(mob[q,0]) if mobknown[q] else None,
                            next_zombie_count=int(mob[q,4]) if mobknown[q] else None,
                            current_cow_count=int(mob[q,1]) if mobknown[q] else None,
                            next_cow_count=int(mob[q,5]) if mobknown[q] else None,
                            current_adjacent_zombies=int(mob[q,8]) if mobknown[q] else None,
                            reader_asleep_current=bool(sleep[q]) if sleep[q]>=0 else None))
                    labels.append(dict(episode_id=eps[ei]['id'],start=int(st),scored=scored))
                atom(f'exposure_first128_joint_seed{seed-20260730}.json',dict(seed=seed,windows=batchids,
                    scored_transition_offsets=[1,2],labels=labels))
                if seed==20260731:
                    original=json.loads((CAN/'joint/metrics.jsonl').open().readline())['windows']
                    assert batchids==original,'first JointSampler draw differs from canonical logged window stream'
            if update in (1000,2000,4000,10000):
                ix=np.concatenate(positions);cum+=np.bincount(ix,minlength=N);positions=[]
                prefix[str(update)]=dict(all_targets=profile(cum),common_support=profile(cum,common))
                print(json.dumps(dict(stage='joint',seed=seed,update=update,seconds=round(time.time()-began,2))),flush=True)
        if seed==20260731:
            ck=load(CAN/'joint/step-010000.pt');rngmatch=bool(torch.equal(g.get_state(),ck['sampler']['generator']));del ck
            assert rngmatch
        else:rngmatch=None
        joint[str(seed)]=dict(prefixes=prefix,
            independently_matches_canonical_Raw_final_sampler_rng=rngmatch,
            actual_new_checkpoint_sampler_state_saved=False,
            provenance='Exact source-reconstructed JointSampler stream; current MoP/Full scripts use this seed+1 and corpus. New checkpoint files omit sampler state, so their historical stream is source-supported rather than independently recorded.')
        np.savez_compressed(OUT/f'exposure_joint_seed{seed-20260730}_10k_counts.npz',native_counts=cum,
                            episode_ids=np.array([r['id'] for r in eps]),episode_offsets=off)
    atom('exposure_joint.json',joint)
    # Historical D6 actual index stream, with every one of its five targets.
    g=torch.Generator().manual_seed(11);d6={};cum=np.zeros(N,np.int64);done=0
    for until in (6000,12000,36000):
        idx=d6rows[torch.randint(len(d6rows),(until-done,40),generator=g).numpy()]
        ix=short_gid[idx].reshape(-1);cum+=np.bincount(ix,minlength=N);done=until
        d6[str(until)]=dict(all_targets=profile(cum),common_support=profile(cum,common))
    state=load(ROOT/'artifacts/eda/levers_tworlds_v1/state/corrt_raw_teacher_s7_fmamba_di_u36000.state.pt')
    d6rng=bool(torch.equal(g.get_state(),state['order']));assert int(state['update'])==36000 and d6rng;del state
    # Historical D16 +6k continuation starts its own order generator at11.
    g=torch.Generator().manual_seed(11);positions=[]
    main_t=torch.from_numpy(mainlong);term_t=torch.from_numpy(termlong)
    for _ in range(6000):
        term=torch.rand(40,generator=g)<pterm
        row=torch.where(term,term_t[torch.randint(len(term_t),(40,),generator=g)],main_t[torch.randint(len(main_t),(40,),generator=g)]).numpy()
        st=torch.where(term,torch.full((40,),48),torch.randint(0,49,(40,),generator=g)).numpy()
        positions.append(long_gid[row[:,None],st[:,None]+np.arange(15)].reshape(-1))
    cum=np.bincount(np.concatenate(positions),minlength=N)
    statepath=ROOT/'artifacts/eda/levers_tworlds_v1/state/corrt_rawlong_teacher_s7_fmamba_di_L16b40_from36000.state.pt'
    state=load(statepath);d16rng=bool(torch.equal(g.get_state(),state['order']));assert int(state['update'])==6000 and d16rng;del state
    atom('exposure_historical_D.json',dict(D6_prefixes=d6,D6_final_saved_sampler_rng_matches=d6rng,
        D16_plus6000=dict(all_targets=profile(cum),common_support=profile(cum,common)),
        D16_final_saved_sampler_rng_matches=d16rng,
        note='D6 is scratchD seed7 at6k/12k/36k; D16 is its +6k continuation, not the later additional3k control D. Historical draw streams independently match saved final order RNG states.'))
    inputs=[Path(__file__),CAN/'dataset.json',LEDGER,LONG/'labels.pt',ROOT/'artifacts/eda/spatial_pool_v1/pool.json',
            ORACLE/'layouts_valid.npy',ORACLE/'layouts.npy',ROOT/'artifacts/eda/whiteboard/sleep_incidence_masks.pt',
            ROOT/'artifacts/experiments/20260927_levers/tworld.py',
            ROOT/'artifacts/experiments/20260921_readout_ladder/exposure.py']
    atom('exposure_manifest.json',dict(cpu_only=True,threads=1,images_accessed=0,model_or_simulator_calls=0,
        seconds=round(time.time()-began,2),inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        limits=['Exact mob labels cover a selected subset of native support-v2 histories; no population mob rates are inferred.',
                'Sleep is a saved learned-reader label, not an exact state flag. Attack cooldown and attribution remain unknown.',
                'Common support matches native transition pairs, not history length or sampler weighting.',
                'Health decrease is not synonymous with zombie attack.',
                'Recorded DO5/SLEEP6 are requested actions; the simulator overrides requests while already sleeping.',
                'No per-step WTA or gradients can be recovered from these metadata counts.']))
    print(json.dumps(dict(stage='done',seconds=round(time.time()-began,2),coverage=coverage)),flush=True)


if __name__=='__main__':main()
