"""Read-only SHA provenance verification; standard library, no model/tensor loads.

Default: frozen source/cache pins, source snapshots, per-result source pins and
historical Part-A pins only. `--final-checkpoints` must be used only after the
parent confirms all8 results complete; only that mode opens checkpoint files.
Missing baselines never count as evidence that a file is unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[3]
REVIEW=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/backbone_mechanism_v2'
HEX=re.compile(r'^[0-9a-f]{64}$')


def read_json(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    before=p.stat()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):h.update(data)
    after=p.stat()
    stable=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(sha256=h.hexdigest(),bytes=after.st_size,mtime_ns=after.st_mtime_ns,stable_during_read=stable)


def resolve(key):
    p=Path(key)
    return p if p.is_absolute() else ROOT/p


def check(expected,p,cache):
    r=dict(path=str(p),expected_sha256=expected)
    if not expected or not isinstance(expected,str) or not HEX.fullmatch(expected):
        return {**r,'status':'missing_baseline','confirmed_unchanged':False}
    if not p.is_file():return {**r,'status':'missing_file','confirmed_unchanged':False}
    if p not in cache:cache[p]=sha(p)
    r.update(cache[p])
    status=('changed_during_read' if not r['stable_during_read'] else
            ('matched' if r['sha256']==expected else 'mismatch'))
    return {**r,'status':status,'confirmed_unchanged':status=='matched'}


def summarize(checks):
    counts={}
    for c in checks:counts[c['status']]=counts.get(c['status'],0)+1
    return dict(checks=len(checks),status_counts=counts,
                all_required_checks_matched=bool(checks) and all(c['status']=='matched' for c in checks))


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--final-checkpoints',action='store_true',
                   help='Only after parent notification: hash all8 original checkpoints and compare pre-run/result pins.')
    args=a.parse_args();cache={}
    manifest_path=OUT/'run_manifest.json';manifest=read_json(manifest_path)
    manifest_hash=sha(manifest_path)
    primary=manifest.get('source_sha256',{})
    external=manifest.get('additional_source_sha256',{})
    source={};snapshots={}
    for key,expected in {**primary,**external}.items():
        source[key]=check(expected,resolve(key),cache)
    for key,expected in external.items():
        current=resolve(key)
        try:snapshot=OUT/'source_snapshot'/current.relative_to(ROOT)
        except ValueError:
            snapshots[key]=dict(status='missing_snapshot_mapping',path=str(current),confirmed_unchanged=False)
            continue
        snapshots[key]=check(expected,snapshot,cache)
        snapshots[key]['current_matches_snapshot']=bool(source[key]['status']=='matched' and snapshots[key]['status']=='matched')
    historical={};historical_status_path=REVIEW/'STATUS.json'
    historical_note='No historical baseline available; unchanged cannot be established.'
    if historical_status_path.is_file():
        status=read_json(historical_status_path)
        historical_note=('Matches establish unchanged since the independent review at '+str(status.get('checked_utc'))+
                         '; these are not independently acquired hashes from the original Part-A execution.')
        for key in ['artifacts/eda/backbone_mechanism_v1/repr.json',
                    'artifacts/experiments/20261016_spatial_encoder/backbone_mechanism.py',
                    'artifacts/experiments/20261016_spatial_encoder/BACKBONE_MECHANISM_PROTOCOL.md']:
            pin=status.get('source_files',{}).get(key,{}).get('sha256')
            historical[key]=check(pin,ROOT/key,cache)
    else:
        historical['historical_STATUS_baseline']=dict(status='missing_baseline',confirmed_unchanged=False,path=str(historical_status_path))
    aggregate_path=OUT/'grad.json'
    aggregate=read_json(aggregate_path) if aggregate_path.is_file() else {}
    results={};result_source_checks=[];checkpoint_checks=[]
    expected=manifest.get('expected_checkpoints',[])
    initial=manifest.get('checkpoint_sha256_initial_reference',{})
    for seed,step in expected:
        tag=f's{seed}_{step}';path=OUT/(tag+'.json')
        if not path.is_file():
            results[tag]=dict(status='not_yet_present' if not args.final_checkpoints else 'missing_result')
            if args.final_checkpoints:checkpoint_checks.append(dict(tag=tag,status='missing_result',confirmed_unchanged=False))
            continue
        rr=read_json(path)
        item=dict(status='present',result_file_current=sha(path),
                  result_file_immutability_baseline='No independent creation-time result-file SHA baseline; current SHA recorded only.',
                  seed_step_match=(rr.get('seed'),rr.get('step'))==(seed,step),sources={})
        for key,pinned in primary.items():
            recorded=rr.get('sources_sha256',{}).get(key)
            c=check(recorded,resolve(key),cache)
            c['run_manifest_sha256']=pinned
            c['recorded_result_matches_manifest']=recorded==pinned
            if not recorded:c['status']='missing_result_pin';c['confirmed_unchanged']=False
            elif recorded!=pinned:c['status']='result_manifest_pin_mismatch';c['confirmed_unchanged']=False
            item['sources'][key]=c;result_source_checks.append(c)
        name=f'mop_s{seed}@{step}'
        if name in aggregate.get('checkpoints',{}):
            item['aggregate_record']='matched' if aggregate['checkpoints'][name]==rr else 'mismatch'
        else:item['aggregate_record']='not_yet_present' if not args.final_checkpoints else 'missing'
        if args.final_checkpoints:
            cp=ROOT/f'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s{seed}/step-{step:06d}.pt'
            baseline=initial.get(tag,{})
            cc=check(baseline.get('sha256'),cp,cache)
            cc.update(tag=tag,baseline_reference=baseline.get('reference'),
                      recorded_result_checkpoint_sha256=rr.get('checkpoint_sha256'),
                      result_checkpoint_path_matches=resolve(rr.get('checkpoint',''))==cp)
            cc['result_matches_initial_baseline']=rr.get('checkpoint_sha256')==baseline.get('sha256') and bool(baseline.get('sha256'))
            cc['result_matches_current_file']=rr.get('checkpoint_sha256')==cc.get('sha256') and bool(cc.get('sha256'))
            if cc['status']=='matched' and not all([cc['result_matches_initial_baseline'],cc['result_matches_current_file'],cc['result_checkpoint_path_matches']]):
                cc['status']='checkpoint_result_pin_or_path_mismatch';cc['confirmed_unchanged']=False
            item['checkpoint_integrity']=cc;checkpoint_checks.append(cc)
        results[tag]=item
    fixed_checks=list(source.values())+list(snapshots.values())+list(historical.values())+result_source_checks
    bad_results=[k for k,v in results.items() if v.get('status')=='present' and
                 (not v['seed_step_match'] or v['aggregate_record']=='mismatch')]
    all_results_ready=bool(expected) and all(v['status']=='present' for v in results.values())
    result=dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                phase='final_checkpoints' if args.final_checkpoints else 'source_only',
                verifier_sha256=sha(Path(__file__))['sha256'],
                manifest_current=manifest_hash,
                source_checks=source,external_snapshot_checks=snapshots,
                historical_part_A_checks=historical,historical_baseline_scope=historical_note,
                per_result=results,source_summary=summarize(fixed_checks),
                result_summary=dict(expected=len(expected),present=sum(v['status']=='present' for v in results.values()),
                                    all_expected_present=all_results_ready,identity_or_aggregate_mismatches=bad_results,
                                    aggregate_claims_complete=aggregate.get('complete'),
                                    aggregate_scope='Current aggregate/result equality confirms coherence, not prior file immutability.'),
                checkpoint_summary=(summarize(checkpoint_checks) if args.final_checkpoints else
                                    dict(status='deferred_until_parent_notifies_all8_complete',files_opened=0)),
                no_model_or_tensor_loads=True,no_corpus_passes=True,
                limits=['Hashes establish equality to the explicitly recorded baselines, not correctness of numerical/scientific conclusions.',
                        'A missing baseline is not confirmed unchanged.',
                        'Result JSON current hashes have no independent creation-time baseline.'])
    result['all8_checkpoint_originals_unchanged_vs_recorded_pre_run_baselines']=(
        len(checkpoint_checks)==8 and all_results_ready and all(c['status']=='matched' for c in checkpoint_checks)
        if args.final_checkpoints else None)
    dest=OUT/'integrity.json'
    if dest.is_file() and args.final_checkpoints:
        old=read_json(dest)
        if old.get('phase')=='source_only':
            result['prior_source_only_check']=dict(checked_utc=old['checked_utc'],source_summary=old['source_summary'],
                                                  result_summary=old['result_summary'],verifier_sha256=old['verifier_sha256'])
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['phase','source_summary','result_summary','checkpoint_summary',
                                         'all8_checkpoint_originals_unchanged_vs_recorded_pre_run_baselines']},indent=2))


if __name__=='__main__':main()
