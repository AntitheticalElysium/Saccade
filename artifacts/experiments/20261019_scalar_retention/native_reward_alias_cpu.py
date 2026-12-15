"""One actual simulator counterfactual: hidden achievement novelty versus RGB."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
from prepare_cpu import *
BASE=OUT;OUT=BASE/'corrected_followthrough'

def run():
    settings();assert all(d.platform=='cpu' for d in jax.devices())
    manifest=json.loads((BASE/'data_manifest.json').read_text());selected=None
    for r in manifest['roots']:
        if r['split']!='fit':continue
        q=load(BASE/f"native/{r['id']}.pt")
        novelty=q['stats'][:,0,0,14]-q['base'][14]
        if bool(novelty.gt(0).any()):selected=r;action=int(novelty.gt(0).nonzero()[0]);break
    assert selected is not None;r=selected
    state=RP.advance_to(r['shard'],r['slot'],r['t'])
    keys=jax.random.split(jax.random.PRNGKey(r['key_seed']),8).reshape(2,4,2)[0]
    env,params,_,step,render=RP.env_and_render()
    _,nxt,_,_,_=step(keys[0],state,jnp.asarray(action))
    newly=nxt.achievements & ~state.achievements;assert bool(newly.any())
    changed=state.replace(achievements=state.achievements|newly)
    current0=np.array(render(state));current1=np.array(render(changed));assert np.array_equal(current0,current1)
    actions=jnp.asarray([action,*r['tail']])[None];kk=keys[None]
    old=forks(state,kk,actions);new=forks(changed,kk,actions)
    rgb0,stats0,visible0,reward0,dead0=[np.array(a) for a in old]
    rgb1,stats1,visible1,reward1,dead1=[np.array(a) for a in new]
    physical=[i for i in range(21) if i!=14]
    assert np.array_equal(rgb0,rgb1) and np.array_equal(stats0[...,physical],stats1[...,physical])
    assert np.array_equal(visible0,visible1) and np.array_equal(dead0,dead1)
    assert not np.array_equal(reward0,reward1)
    source=pins([Path(__file__),HERE/'NATIVE_REWARD_ALIAS_PLAN.md',HERE/'prepare_cpu.py',Path(RP.__file__),BASE/'data_manifest.json',
        ROOT/'.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py',ROOT/'.venv/lib/python3.12/site-packages/craftax/craftax_classic/renderer.py'])
    summary=dict(complete=True,device='cpu',root=r,action=action,new_bits=np.flatnonzero(np.array(newly)).tolist(),current_rgb_maxabs=int(np.abs(current0.astype(int)-current1.astype(int)).max()),
        future_rgb_h1_h4_maxabs=int(np.abs(rgb0.astype(int)-rgb1.astype(int)).max()),physical_stats_maxabs=float(np.abs(stats0[...,physical]-stats1[...,physical]).max()),
        termination_equal=True,original_rewards=reward0.tolist(),already_earned_rewards=reward1.tolist(),original_h4_reward=float(reward0.sum()),already_earned_h4_reward=float(reward1.sum()),
        source_sha256=source,scope='Native counterfactual source falsifier; no model fitting, dataset replacement or changed primary endpoint')
    save(OUT/'native_reward_alias.pt',dict(current=torch.from_numpy(current0),future=torch.from_numpy(rgb0),summary=summary))
    write(OUT/'native_reward_alias.json',summary);log(stage='native_reward_alias_verified',**summary)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
