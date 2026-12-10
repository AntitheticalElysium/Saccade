"""Read-only, single-thread CPU review of Claude's live T1/T2/T3 work. No GPU allocation or job mutation."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib, json, hashlib
from pathlib import Path
import numpy as np
import torch

F=importlib.import_module('artifacts.experiments.20261106_decision_levels.finetune')
HERE=Path(__file__).resolve().parent

def sigma_checks():
    flags=np.array([False,True,False,True,True,False],bool)
    target=np.random.default_rng(92).integers(-1,len(flags),size=(16,264))
    result={};states={};glimpse={}
    cfg={'edm':{'train_sigma':{'lognormal_loc':-.4,'lognormal_scale':1.2,'min':.002,'max':20.}}}
    for arm in ('C','H','F'):
        obj=object.__new__(F.Sigma)
        obj.arm,obj.flags,obj.gen=arm,flags,torch.Generator(device='cpu').manual_seed(611)
        obj.calls,obj.target,obj.band=0,target,[]
        torch.manual_seed(777)
        physical=obj(target.shape,cfg,torch.device('cpu'))
        glimpse[arm]=obj(target.shape,cfg,torch.device('cpu'))
        states[arm]=torch.get_rng_state().clone()
        eligible=torch.as_tensor(flags[np.maximum(target,0)]&(target>=0))
        result[arm]={'calls':obj.calls,'band_fraction':obj.band,
            'fraction_sigma_above_10':float((physical>10).float().mean()),
            'fraction_above_10_in_sleep':float((physical[eligible]>10).float().mean()),
            'fraction_above_10_elsewhere':float((physical[~eligible]>10).float().mean())}
        if arm=='F':
            torch.manual_seed(777);orig=F.ORIG(target.shape,cfg,torch.device('cpu'))
            assert torch.equal(physical[~eligible],orig[~eligible]),'F changed non-asleep frame sigmas'
    assert all(torch.equal(states['C'],s) for s in states.values())
    assert all(torch.equal(glimpse['C'],s) for s in glimpse.values())
    result['mechanics']={'global_rng_equal':True,'glimpse_levels_bitwise_equal':True,
        'F_changes_only_asleep_previous_state':True,'first_physical_second_glimpse_calls':True}
    return result

def label_check():
    # A label-defined split in deliberately permuted order tests the function without loading image shards.
    L=np.load(F.CV.LABELS/'s0_train_labels.npz')
    chosen=np.random.default_rng(611).choice(len(L['ep_T']),128,replace=False)
    eps=[F.D.Episode(int(L['ep_shard'][e]),int(L['ep_slot'][e]),int(L['ep_T'][e]),'') for e in chosen]
    flags=F.asleep_prev({'train':eps})
    off=F.D.frame_offsets(eps);soff=np.r_[0,np.cumsum(L['ep_T']+1)]
    sleep=L['s_sleep'];matched=0
    for i,e in enumerate(chosen):
        assert not flags[off[i]]
        expect=sleep[soff[e]:soff[e+1]-1]
        assert np.array_equal(flags[off[i]+1:off[i+1]],expect)
        matched+=len(expect)
    return {'permuted_episodes':len(chosen),'previous_states_exact':matched,'reset_flags_false':True}

def first_reliance():
    z=torch.load(F.HERE/'readings/t1.pt',weights_only=False,map_location='cpu')
    grid=list(z['grid']);out={}
    for kind in ('sleep','energy','coal','wood','movement'):
        rows=[r for r in z['rows'] if r['kind']==kind]
        x=np.stack([[m['f'] for m in r['members']] for r in rows])
        reliance=abs(x[:,:,2]-x[:,:,1]).mean((0,3))
        out[kind]={'pairs':len(rows),'reliance_member0':dict(zip(map(str,grid),reliance[0].tolist())),
                   'reliance_member1':dict(zip(map(str,grid),reliance[1].tolist()))}
        want=json.loads((F.HERE/'readings/t1.json').read_text())[kind]['reliance_by_sigma']
        assert np.allclose(reliance.mean(0),list(want.values()),atol=.000501,rtol=0)
    return out

def running_identity():
    p=F.OUT/'C/log.jsonl'
    rows=[json.loads(l) for l in p.read_text().splitlines() if l]
    ident=rows[0]['identity']
    digest=hashlib.sha256((F.HERE/'finetune.py').read_bytes()).hexdigest()
    assert digest==ident['script_sha256'],'running source changed since C launch'
    return {'script_hash_matches_C':True,'declared_updates':ident['updates'],
            'last_logged_update':next(r['update'] for r in rows[::-1] if 'update' in r),
            'expected_sigma_above_10':{'C':.012156263189070832,'H':.25+.75*.012156263189070832,
                'F_given_asleep':.8+.2*.012156263189070832}}

def main():
    torch.set_num_threads(1)
    result={'sigma':sigma_checks(),'labels':label_check(),'reliance':first_reliance(),'identity':running_identity()}
    (HERE/'CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
