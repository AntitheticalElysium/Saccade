"""Verify original TRAIN cache and fix paired mixed-length sampling tapes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from common import *
import time

def run():
    torch.set_num_threads(4);dest=OUT/'data.pt';paths=[HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',HERE/'common.py',Path(__file__),LEDGER,POOL/'manifest.json',POOL/'labels.pt',BRIDGE,*PARENTS.values(),ROOT/'artifacts/lewm_m4_canonical/raw/dataset_audit.json']
    source=pins(paths)
    if dest.exists():assert load(dest)['source_sha256']==source;print('verified data already complete');return
    tick=time.time();m=json.loads((POOL/'manifest.json').read_text());assert m['status']=='complete';assert sha(LEDGER)==m['contract']['ledger_sha256']
    assert sha(POOL/'labels.pt')==m['labels_sha256'];print(json.dumps(dict(stage='hashing_full_raw_cache',GiB=(POOL/'tokens.f16').stat().st_size/2**30)),flush=True)
    assert sha(POOL/'tokens.f16')==m['tokens_sha256'];print(json.dumps(dict(stage='raw_cache_hash_verified',seconds=time.time()-tick)),flush=True)
    rows=[json.loads(x) for x in LEDGER.read_text().splitlines()];labels=load(POOL/'labels.pt');audit=json.loads((ROOT/'artifacts/lewm_m4_canonical/raw/dataset_audit.json').read_text())
    allowed={r['id'] for r in audit['episodes'] if r['split']=='train' and r['uniform']};assert all(r['episode_id'] in allowed for r in rows)
    assert tuple(m['contract']['shape'])==(len(rows),64,81,192);assert labels['actions'].shape==(len(rows),63)
    assert bool(labels['alive'][:,:63].all());assert bool(((labels['actions']>=0)&(labels['actions']<17)).all())
    fold=torch.tensor([int(hashlib.sha256((r['episode_id']+'/pi-outcome-v1').encode()).hexdigest(),16)%10 for r in rows]);fit=torch.where(fold<8)[0];cal=torch.where(fold==8)[0];auditrows=torch.where(fold==9)[0]
    eps={k:{rows[int(i)]['episode_id'] for i in ix} for k,ix in [('FIT',fit),('CAL',cal),('AUDIT',auditrows)]};assert not eps['FIT']&(eps['CAL']|eps['AUDIT']) and not eps['CAL']&eps['AUDIT']
    stats={}
    for seed in (1,2):
        g=torch.Generator().manual_seed(2026101900+seed);rr=[];ss=[]
        for u in range(3000):rr.append(fit[torch.randint(len(fit),(16,),generator=g)]);ss.append(torch.randint(49,(4,),generator=g))
        rr=torch.stack(rr);ss=torch.stack(ss);start=ss.repeat_interleave(4,-1);dead=~labels['alive'][rr,start+15]
        save(OUT/f'tape_s{seed}.pt',dict(rows=rr,starts=ss,seed=2026101900+seed,source_sha256=source))
        stats[str(seed)]=dict(rows=int(rr.numel()),target_transitions=int(rr.numel()*15),last_prediction_terminal_targets=int(dead.sum()),
            final_prediction_terminal_share=float(dead.double().mean()),context_lengths=torch.bincount((ss+15).flatten(),minlength=64).tolist(),
            terminal_row_draws=int(labels['terminal'][rr].sum()))
    st=(POOL/'tokens.f16').stat();save(dest,dict(complete=True,train_rows=fit,cal_rows=cal,audit_rows=auditrows,ledger=rows,
        token_fingerprint=dict(sha256=m['tokens_sha256'],size=st.st_size,mtime_ns=st.st_mtime_ns),shape=m['contract']['shape'],
        support={k:dict(rows=len(ix),episodes=len(eps[k])) for k,ix in [('FIT',fit),('CAL',cal),('AUDIT',auditrows)]},tape_stats=stats,source_sha256=source))
    write(OUT/'data.json',dict(complete=True,tape_stats=stats,seconds=time.time()-tick,source_sha256=source));print(json.dumps(dict(stage='memory_data_complete',tapes=stats)),flush=True)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
