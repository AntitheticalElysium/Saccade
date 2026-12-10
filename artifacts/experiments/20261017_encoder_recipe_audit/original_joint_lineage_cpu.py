"""Read-only CPU metadata audit of canonical Raw/TC and current spatial recipes.

Only reads checkpoint metadata using mmap, saved contracts/manifests, source and
logged window IDs. Does not construct models, encode images, optimize, replay the
simulator or inspect sealed evaluation data. Writes only isolated audit JSON.
"""
import collections
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import torch

ROOT = Path(__file__).resolve().parents[3]
CAN = ROOT/'artifacts/lewm_m4_canonical'
SP = ROOT/'artifacts/experiments/20261016_spatial_encoder'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def digest_tensor(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def diff(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        result={}
        for k in a.keys()|b.keys():
            result.update(diff(a.get(k,'<missing>'),b.get(k,'<missing>'),f'{path}.{k}'.lstrip('.')))
        return result
    return {} if a==b else {path:{'canonical':a,'current':b}}


def main():
    torch.set_num_threads(2)
    result=dict(schema='original_joint_lineage_cpu_v1',cpu_only=True,canonical={},
                current_recipe=read(ROOT/'d4mj/recipes/lewm_mamba_raw.json'))
    for arm in ('raw','tc'):
        p=CAN/arm/'joint/step-010000.pt'
        ck=torch.load(p,weights_only=False,mmap=True,map_location='cpu')
        contract=ck['dataset'];audit=contract['audit'];rows=audit['episodes']
        sources=[]
        for s in contract['sources']:
            source=dict(path=s['path'],recorded_manifest_sha256=s['sha256'],episodes=s['episodes'])
            f=ROOT/s['path']/'manifest.json';m=read(f)
            source.update(current_manifest_sha256=sha(f),recorded_matches_current=sha(f)==s['sha256'],
                          current_split_episode_counts=m['split_episode_counts'],
                          current_collector_training_access=m.get('collector_training_access','unknown'))
            sources.append(source)
        by={r['id']:r for r in rows}
        budget=collections.Counter();seen=set();h=hashlib.sha256();bad=0;updates=0
        for line in (CAN/arm/'joint/metrics.jsonl').open():
            row=json.loads(line);updates+=1
            for eid,start in row['windows']:
                r=by[eid];budget[r['split']]+=1;seen.add(eid)
                bad+=not(0<=start<=r['steps']-3)
                h.update(json.dumps([eid,start],separators=(',',':')).encode())
        eligible=[r for r in rows if r['split']=='train' and r['uniform'] and r['steps']>=3]
        index=read(CAN/arm/'joint/checkpoints.json')
        result['canonical'][arm]=dict(
            checkpoint=str(p.relative_to(ROOT)),recorded_checkpoint_sha256=index['snapshots'][p.name],
            phase=ck['phase'],step=ck['step'],recipe_id=ck['recipe_id'],config=ck['config'],
            dataset_sha256=contract['sha256'],split_counts=audit['split_counts'],split_digest=audit['split_digest'],
            total_transitions=audit['transitions'],train_transitions=sum(r['steps'] for r in rows if r['split']=='train'),
            eligible_train_episodes=len(eligible),eligible_train_4frame_windows=sum(r['steps']-2 for r in eligible),
            initial_identity=ck['initial_identity'],sampler_draws=ck['sampler']['draws'],
            sampler_final_rng_sha256=digest_tensor(ck['sampler']['generator']),
            projection_final_rng_sha256=digest_tensor(ck['projection_rng']),
            scheduler=ck.get('scheduler'),capabilities=ck.get('capabilities'),
            saved_execution=ck.get('sources',{}).get('execution'),sources=sources,
            log_audit=dict(updates=updates,windows_by_split=dict(budget),distinct_episodes=len(seen),
                           invalid_window_starts=bad,ordered_window_id_start_sha256=h.hexdigest()),
            recipe_difference_from_current_raw_recipe=diff(ck['config'],result['current_recipe']))
        del ck
    sources=result['canonical']['raw']['sources']
    manifest_shas=[s['current_manifest_sha256'] for s in sources]
    # d4mj.config.canonical_json uses compact sorted JSON with no spaces.
    merged=hashlib.sha256(json.dumps(manifest_shas,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result['current_merged_manifest_sha256_recomputed']=merged
    result['current_merged_manifest_matches_canonical']=merged==result['canonical']['raw']['dataset_sha256']
    result['raw_tc_same_ordered_logged_windows']=result['canonical']['raw']['log_audit']['ordered_window_id_start_sha256']==result['canonical']['tc']['log_audit']['ordered_window_id_start_sha256']
    result['raw_tc_same_final_sampler_state']=result['canonical']['raw']['sampler_final_rng_sha256']==result['canonical']['tc']['sampler_final_rng_sha256']
    result['earlier_support_only_pair']={}
    for arm in ('raw','tc'):
        d=ROOT/'artifacts/lewm_gates_20260906/paired'/arm/'joint'
        p=d/'step-010000.pt'
        old=torch.load(p,weights_only=False,mmap=True,map_location='cpu')
        result['earlier_support_only_pair'][arm]=dict(
            checkpoint=str(p.relative_to(ROOT)),recorded_checkpoint_sha256=read(d/'checkpoints.json')['snapshots'][p.name],
            dataset_sha256=old['dataset']['sha256'],split_counts=old['dataset']['audit']['split_counts'],
            step=old['step'],recipe_id=old['recipe_id'],initial_identity=old['initial_identity'],
            sampler_draws=old['sampler']['draws'],saved_execution=old['sources']['execution'],
            distinct_from_canonical_checkpoint=read(d/'checkpoints.json')['snapshots'][p.name]!=result['canonical'][arm]['recorded_checkpoint_sha256'])
        del old
    result['new_campaign_metadata']={}
    for arm in ('stage2_mop_sig_s1','stage2_mop_sig_s2','stage2_full_sig_s1','stage2_full_sig_s2','stage2_rawpred_s1','stage2_rawpred_s2'):
        d=ROOT/'artifacts/eda/spatial_encoder_v1'/arm
        p=d/'step-010000.pt';ck=torch.load(p,weights_only=False,mmap=True,map_location='cpu')
        result['new_campaign_metadata'][arm]=dict(arm=read(d/'arm.json'),checkpoint=str(p.relative_to(ROOT)),
            saved_top_level_keys=list(ck),update=ck['update'],seed=ck.get('seed'),encoder_spec=ck.get('encoder_spec'),
            stage=ck.get('stage'),embedded_dataset_contract='dataset' in ck,
            optimizer_groups=[{k:v for k,v in g.items() if k!='params'}|{'parameter_tensors':len(g['params'])} for g in ck['optimizer']['param_groups']])
        del ck
    result['limits']=[
        'Current source manifests match immutable canonical checkpoint pins. The current spatial scripts use those two sources with the same sampler, but their checkpoints do not embed dataset contracts or sampler state.',
        'Canonical recorded file hashes are copied from checkpoints.json, not recomputed over all weight files.',
        'No current episode observation shards were read; no simulator or model computation occurred.',
        'Original pre-M4 support-only experiments are a separate lineage from the canonical Raw@10000 used by spatial controls.']
    files=[Path(__file__),SP/'spatial_encoder.py',SP/'raw_predictor.py',ROOT/'d4mj/data.py',ROOT/'d4mj/lewm.py',ROOT/'d4mj/train.py',ROOT/'d4mj/recipes/lewm_mamba_raw.json',CAN/'pair.json',CAN/'pair_axis.json']
    result['audit_sources_sha256']={str(p.relative_to(ROOT)):sha(p) for p in files}
    out=ROOT/'artifacts/eda/encoder_recipe_audit_v1';out.mkdir(parents=True,exist_ok=True)
    (out/'original_joint_lineage_cpu.json').write_text(json.dumps(result,indent=1)+'\n')
    print(json.dumps({k:result[k] for k in ('current_merged_manifest_sha256_recomputed','current_merged_manifest_matches_canonical','raw_tc_same_ordered_logged_windows','raw_tc_same_final_sampler_state')},indent=1))
    for arm,v in result['canonical'].items():
        print(arm,json.dumps({k:v[k] for k in ('split_counts','train_transitions','eligible_train_episodes','eligible_train_4frame_windows','sampler_draws','log_audit','recipe_difference_from_current_raw_recipe')}))


if __name__ == '__main__':
    main()
