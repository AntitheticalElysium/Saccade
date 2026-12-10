"""Existing reader-held-out/lighting sensitivities and score verification."""
from common import *
from score_fan_cpu import multies

def run():
    torch.set_num_threads(4);old=load(OLD/'targets.pt');f=load(OUT/'simulator_fan.pt')['facts'];r=load(OUT/'fan_per_root.pt')['values']
    cpath=BASE/'learned_innovation/eval_u3000_h01/analysis_contract.json';contract=json.loads(cpath.read_text())
    test=torch.tensor([x['episode_id']in set(contract['TEST'])for x in old['roots']]);assert int(test.sum())==50
    masks=dict(all=torch.ones(200,dtype=torch.bool),bright=old['bright'],reader_TEST50=test)
    q=f['mob'][...,[22,30,32,40],0].any(-1).any(-1).double().mean(1);out={}
    support={}
    for name in NAMES:
        z=load(OUT/f'decoded_{name}.pt');out[name]={}
        if name!='D_parent_ref':
            h=z['hud'][:,:,0];count=z['mob']['real'][:,:,0,:,:3].sum(-2)
            support[name]=dict(H1_HUD_max_range=float((h.max(1).values-h.min(1).values).abs().max()),
                H1_mob_count_max_range=(count.max(1).values-count.min(1).values).max(0).values.tolist())
        for reader in ('real','bank'):
            pp=z['mob'][reader][...,[22,30,32,40],0].any(-1).any(-1).double().mean(1)
            out[name][reader]={group:dict(predicted_danger=summary(pp,m),simulator_danger=summary(q,m),
                danger_bias=summary(pp-q,m),mob_path_ES=summary(r[name][reader+'_mob_path_ES_H16'],m),
                mob_ES_minus_D=summary(r[name][reader+'_mob_path_ES_H16']-r['D_parent_ref'][reader+'_mob_path_ES_H16'],m))for group,m in masks.items()}
    # Independently expand finite and off-diagonal energy terms on a small tape.
    g=np.random.default_rng(2026101808);x=g.normal(size=(3,4,5));y=g.normal(size=(3,6,5))
    for finite in (False,True):
        expected=[]
        for i in range(3):
            cross=sum(np.sqrt(sum((x[i,j,d]-y[i,k,d])**2 for d in range(5)))for j in range(4)for k in range(6))/24
            pairs=[(j,k)for j in range(4)for k in range(4)if finite or j!=k]
            spread=sum(np.sqrt(sum((x[i,j,d]-x[i,k,d])**2 for d in range(5)))for j,k in pairs)/len(pairs)
            expected.append((cross-.5*spread)/np.sqrt(5))
        assert np.max(np.abs(multies(torch.tensor(x),torch.tensor(y),finite).numpy()-expected))<1e-12
    dead=f['dead'];assert not (dead[:,:,:-1]&~dead[:,:,1:]).any()
    for key in ('hud','position','mob','sleep'):
        a=f[key];mask=dead[:,:,:-1]
        same=a[:,:,1:]==a[:,:,:-1]
        if same.ndim>3:same=same.flatten(3).all(-1)
        assert same[mask].all(),key
    source=pins([HERE/'common.py',HERE/'score_fan_cpu.py',Path(__file__),cpath,OUT/'fan_per_root.pt',OUT/'simulator_fan.pt',OLD/'targets.pt',*[OUT/f'decoded_{n}.pt'for n in NAMES]])
    count=f['mob'][:,:,0].sum(-2)
    support['simulator']=dict(H1_roots_with_count_variation=(count.max(1).values>count.min(1).values).sum(0).tolist(),
        H1_roots_with_health_variation=int((f['hud'][:,:,0,0].max(1).values>f['hud'][:,:,0,0].min(1).values).sum()))
    write(OUT/'qualification.json',dict(complete=True,summary=out,H1_noise_support=support,checks=dict(independent_energy_expansion_agrees=True,terminal_absorption_exact=True),source_sha256=source))
    print('qualification complete')
if __name__=='__main__':run()
