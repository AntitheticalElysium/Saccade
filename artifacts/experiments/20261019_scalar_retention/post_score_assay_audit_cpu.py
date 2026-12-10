"""No-fit decomposition of fixed readouts and actual native reward labels."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
BASE=OUT;OUT=BASE/'corrected_followthrough'

def run():
    settings();assert json.loads((OUT/'result.json').read_text())['complete']
    labels=load(OUT/'evaluation/native_labels.pt');results={}
    for subset in ('audit','dev'):
        first=load(OUT/'readers/s1_parent_full_native.pt');ri=first['root_indices'][subset]
        roots=[labels['roots'][i] for i in ri.tolist()];groups={}
        for i,r in enumerate(roots):groups.setdefault(r['episode_id'],[]).append(i)
        def ep(x):return torch.stack([x[ii].mean(0) for ii in groups.values()])
        y=labels['y'][ri,:,:,1];yc=y.mean(2);yc=yc-yc.mean(1,keepdim=True)
        zero_action=yc.square().mean(1);zero_reward=y.square().mean((1,2));scores={}
        for seed in (1,2):
            for arm in ('parent','simple','regret'):
                name=f's{seed}_{arm}_full';q=load(OUT/f'readers/{name}_native.pt');assert torch.equal(ri,q['root_indices'][subset])
                for family,p in q['prediction'][subset].items():
                    pr=p[:,:,1];pc=pr-pr.mean(1,keepdim=True)
                    pv=pc.square().mean(1);cov=(pc*yc).mean(1);mse=(pc-yc).square().mean(1)
                    assert torch.allclose(mse,zero_action+pv-2*cov,atol=1e-6,rtol=1e-5)
                    risk=(pr[:,:,None]-y).square().mean((1,2))
                    scores[f'{name}_{family}']=dict(target_action_variance=float(ep(zero_action).mean()),prediction_action_variance=float(ep(pv).mean()),
                        action_covariance=float(ep(cov).mean()),action_mse=float(ep(mse).mean()),action_gain_over_zero=bootstrap_mean(ep(zero_action-mse).numpy()),
                        reward_gain_over_zero=bootstrap_mean(ep(zero_reward-risk).numpy()))
        ach=[];health=[];maxdiff=0.
        for i,r in enumerate(roots):
            q=load(BASE/f"native/{r['id']}.pt")
            da=q['stats'][:,:,-1,14].float()-q['base'][14]
            dh=.1*(q['stats'][:,:,-1,0].float()-q['base'][0])
            diff=float((da+dh-y[i]).abs().max());maxdiff=max(maxdiff,diff);assert diff<1e-6
            ach.append(da);health.append(dh)
        a=torch.stack(ach);h=torch.stack(health)
        composition=dict(max_reward_identity_error=maxdiff,achievement_second_moment=float(ep(a.square().mean((1,2))).mean()),
            health_second_moment=float(ep(h.square().mean((1,2))).mean()),cross_term=float(ep((2*a*h).mean((1,2))).mean()),
            reward_second_moment=float(ep(zero_reward).mean()),achievement_episodes=sum(bool(a[ii].ne(0).any()) for ii in groups.values()))
        results[subset]=dict(models=scores,reward_composition=composition)
    game=ROOT/'.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py'
    renderer=game.with_name('renderer.py');assert 'achievements' not in renderer.read_text()
    sources=pins([Path(__file__),HERE/'POST_SCORE_ASSAY_AUDIT.md',OUT/'result.json',OUT/'evaluation/native_labels.pt',game,renderer])
    write(OUT/'post_score_assay_audit.json',dict(complete=True,no_refits=True,results=results,source_sha256=sources,
        interpretation='Fixed-reader accessibility only; failed reward control and baseline performance prevent information-loss or world-improvement claims'))
    log(stage='post_score_assay_audit_complete',results=results);assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
