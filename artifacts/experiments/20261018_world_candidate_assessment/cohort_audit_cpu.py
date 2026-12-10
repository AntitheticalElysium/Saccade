"""Episode/split and actual terminal support of the reused panel; metadata only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,torch
from shared import ROOT,HERE,OUT,BASE,load,write,pins

def run():
    torch.set_num_threads(2);p=load(BASE/'panel.pt');t=load(OUT/'targets.pt')
    dataset=ROOT/'artifacts/lewm_m4_canonical/raw/dataset.json';d=json.loads(dataset.read_text());ep={e['id']:e for e in d['contract']['audit']['episodes']}
    ledger=ROOT/'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'
    train_ids={json.loads(line)['episode_id'] for line in ledger.read_text().splitlines()};rootids={r['episode_id'] for r in p['roots']}
    assert not train_ids&rootids;assert all(ep[r]['split']=='dev' for r in rootids)
    store=ROOT/'artifacts/craftax_support_v2';manifest=json.loads((store/'manifest.json').read_text())
    terminal=[];truncated=[];before_end=[];action_equal=[];causes={};recorded_hashes={}
    for i,r in enumerate(p['roots']):
        row=manifest['shards'][r['shard']];path=store/row['file'];s=load(path)['episodes'][r['slot']]
        assert s['episode_id']==r['episode_id'] and s['split']=='dev'
        a,b=r['t'],r['t']+16
        terminal.append(bool(s['terminated'][a:b].any()));truncated.append(bool(s['truncated'][a:b].any()))
        before_end.append(b<len(s['actions_taken']))
        equal=torch.equal(s['actions_taken'][a-15:b],p['actions'][i]);assert equal;action_equal.append(equal)
        causes[s['terminal_cause']]=causes.get(s['terminal_cause'],0)+1
        recorded_hashes[str(path.relative_to(ROOT))]=row.get('sha256')
    v=t['hud'][:,1:,0]
    write(OUT/'cohort_audit.json',dict(roots=len(rootids),world_TRAIN_episode_overlap=0,all_root_splits_DEV=True,
        recorded_action_windows_exact=True,recorded_futures_with_termination=sum(terminal),
        recorded_futures_with_truncation=sum(truncated),windows_finish_strictly_before_episode_end=sum(before_end),
        health_min_in_recorded_future=float(v.min()),episodes_eventual_terminal_cause=causes,
        root_action_sleep=int((t['actions'][:,0]==6).sum()),root_sleeping=int(t['sleep'][:,0].sum()),
        future_true_health_drop_steps=int((v<=t['hud'][:,:-1,0]-.5).sum()),
        roots_with_future_true_health_drop=int((v<=t['hud'][:,:-1,0]-.5).any(1).sum()),
        limitation='The builder requires16 future observations and samples before the episode end. This panel does not validate death/continuation or counterfactual action outcomes; survival-based selection can affect physical forecast comparisons.',
        archive_shard_hashes_declared_by_source_manifest=recorded_hashes,
        source_sha256=pins([HERE/'cohort_audit_cpu.py',BASE/'panel.pt',BASE/'snap_visible.pt',dataset,ledger,store/'manifest.json',
            ROOT/'artifacts/experiments/20261012_oracle/build.py'])))
    print(dict(roots=200,terminal_futures=sum(terminal),truncated_futures=sum(truncated),strictly_pre_end=sum(before_end),min_health=float(v.min())),flush=True)

if __name__=='__main__':run()
