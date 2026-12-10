"""Verify final source bindings and frozen-model/output contracts on CPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import numpy as np
import torch
from common import *

def run():
    torch.set_num_threads(4)
    assert json.loads((OUT/'evaluation_complete.json').read_text())['complete']
    expected={};records=[]
    def check_sources(label,record):
        records.append(label)
        for field in ('source_sha256','artifact_sha256'):
            for path,value in record.get(field,{}).items():
                assert path not in expected or expected[path]==value,(label,path,'conflicting source identity')
                expected[path]=value
    for filename in ('data_complete.json','features_complete.json','heads_complete.json','reward_only_complete.json',
            'reward_encoding.json','context15.json','reward_join.json','reader_checks_final.json',
            'label_baselines.json','coverage.json','sleep_alias_data.json','dev_label_structure.json','evaluation_complete.json','scores.json'):
        check_sources(filename,json.loads((OUT/filename).read_text()))
    tape=load(OUT/'train_tape.pt');dev=load(OUT/'dev.pt');check_sources('train_tape.pt',tape);check_sources('dev.pt',dev)
    groups={s:{e for e,k in zip(tape['episode_id'],tape['split']) if k==s} for s in ('FIT','CAL','AUDIT')}
    assert not groups['FIT']&(groups['CAL']|groups['AUDIT']) and not groups['CAL']&groups['AUDIT']
    audit_path=ROOT/'artifacts/lewm_m4_canonical/raw/dataset_audit.json'
    allowed={e['id'] for e in json.loads(audit_path.read_text())['episodes'] if e['split']=='train' and e['uniform']}
    assert set(tape['episode_id'])<=allowed
    partition_path=ROOT/'artifacts/experiments/20260921_readout_ladder/evidence/root_partition.json'
    partition=json.loads(partition_path.read_text());dev_seeds=set(dev['seeds'].tolist())
    assert dev_seeds<=set(partition['fit_dev']['seeds']) and not dev_seeds&set(partition['reserved_for_gate']['seeds'])
    assert len(dev['roots'])==200 and len(set(dev['seeds'].tolist()))==143
    ctx=load(OUT/'context15_tokens.pt');assert torch.equal(ctx['tokens'][:,-8:],dev['tokens'])
    for filename in ('context15.pt','context15_tokens.pt','real_h1_tokens.pt','real_reward_tokens.pt','reward_dev.pt'):
        check_sources(filename,load(OUT/filename))
    assert dev['P'].shape==(200,17,16) and bool((dev['P'][:,:,1:]>=dev['P'][:,:,:-1]).all())
    reward=load(OUT/'reward_dev.pt');assert torch.allclose(reward['reward'],reward['achievement_delta']+.1*reward['health_delta'])
    metadata={};root_outputs=None;initials={};parameter_counts=set()
    for name in NAMES:
        feature=json.loads((OUT/f'features_{name}.json').read_text());check_sources(f'features_{name}.json',feature)
        assert feature['BN_modules']==0 and feature['module_unchanged'] and feature['causal_dummy_effect']==0
        expected[str((OUT/f'belief_{name}.npy').relative_to(ROOT))]=feature['features_sha256']
        e=load(OUT/f'evaluation_{name}.pt');check_sources(f'evaluation_{name}.pt',e)
        assert e['complete'] and e['world_digest_before']==e['world_digest_after']==feature['module_digest']
        assert e['BN_modules']==0 and e['real_context']==15
        M=1 if name=='D_parent_ref' else 8;assert e['M']==M
        assert e['health'].shape==(200,17,M,16) and torch.isfinite(e['health']).all()
        for key,row in e['outputs'].items():
            for v in row.values():assert v.shape==(200,17,M,16) and torch.isfinite(v).all()
            assert torch.allclose(e['reward_H1_mixture'][key].sum(-1),torch.ones(200,17),atol=1e-5)
            route,seed=key.split('_r');parent='root_control' if route=='root' else name
            h=load(OUT/f'head_{parent}_{route}_r{seed}.pt');check_sources(f'head_{parent}_{route}_r{seed}.pt',h)
            assert h['training_updates']==2000 and not h['world_training'] and not h['policy_training']
            assert h['calibration']['fit_split']=='CAL, world TRAIN episodes only'
            assert e['reader_metadata'][key]['reader_digest']==h['final_reader_digest']
            assert e['reader_metadata'][key]['head_sha256']==sha(OUT/f'head_{parent}_{route}_r{seed}.pt')
            parameter_counts.add(h['parameter_count']);seed=int(seed)
            assert seed not in initials or initials[seed]==h['initial_reader_digest']
            initials[seed]=h['initial_reader_digest']
        assert len(parameter_counts)==1
        direct=e['direct_root_H1']
        if root_outputs is None:root_outputs=direct
        for key,fields in direct.items():
            for field,v in fields.items():assert torch.equal(v,root_outputs[key][field]),(name,key,field,'root control changed')
            assert torch.equal(e['outputs'][key]['logit_alive'][:,:,:,0],fields['logit_alive'][:,:,None].expand(-1,-1,M))
        for key,row in e['reward_only_H1'].items():
            h=load(OUT/f'reward_only_{name}_{key}.pt');check_sources(f'reward_only_{name}_{key}.pt',h)
            assert not h['continuation_trained'] and not e['reward_only_metadata'][key]['continuation_used']
            assert not h['world_training'] and h['training_updates']==2000
            assert h['initial_reader_digest']==initials[int(key[1:])]
            assert e['reward_only_metadata'][key]['reader_digest']==h['final_reader_digest']
            assert torch.allclose(row['reward_probability'].sum(-1),torch.ones(200,17),atol=1e-5)
        metadata[name]=dict(M=M,world_digest=e['world_digest_after'],BN=0,
            synchronized_rollout_seconds=e['timing']['total_rollout_seconds'],
            peak_gpu_allocated_GiB=e['timing']['peak_gpu_allocated_GiB'])
    previous=json.loads((ROOT/'artifacts/eda/world_candidate_assessment_v1/integrity.json').read_text())
    documents={}
    for path,entry in previous['original_manuscripts_unchanged'].items():
        documents[path]=dict(previous_sha256=entry['current_sha256'],current_sha256=sha(ROOT/path))
        assert documents[path]['previous_sha256']==documents[path]['current_sha256'],('manuscript changed',path)
    for i,(path,value) in enumerate(expected.items()):
        assert sha(ROOT/path)==value,('source changed',path)
        if (i+1)%20==0:print(json.dumps(dict(stage='source_integrity',done=i+1,total=len(expected))),flush=True)
    result=dict(complete=True,checked_records=len(records),unique_source_and_data_hashes=len(expected),
        episode_splits_disjoint=True,contexts_last8_bit_equal=True,worlds_and_readers_unchanged=True,
        shared_initial_readers=True,head_parameters=next(iter(parameter_counts)),
        no_world_H1_control_bit_equal_across_models=True,reward_labels_aligned=True,metadata=metadata,
        original_manuscripts_unchanged=documents,
        historical_records_preserved=['reader_checks.json predates fitter source-pin/import amendment',
            'head_pipeline_status.json is the earlier failed wrapper; heads_complete.json is authoritative'],
        source_sha256=pins([HERE/'integrity_cpu.py',HERE/'reader_checks_cpu.py',HERE/'analyse_cpu.py',OUT/'scores.json']))
    write(OUT/'integrity.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':run()
