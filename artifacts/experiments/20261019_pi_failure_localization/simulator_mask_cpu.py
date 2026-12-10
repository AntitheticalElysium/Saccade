"""Minimal CPU falsification of fresh-spawn-only arrival interpretation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
import jax,jax.numpy as jnp
import craftax.craftax_classic.game_logic as GL
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
from craftax.craftax_classic.constants import BlockType,Action

def run():
    assert all(x.platform=='cpu' for x in jax.devices())
    env=CraftaxClassicSymbolicEnvNoAutoReset();params=env.default_params.replace(spawn_cow_chance=0.,spawn_zombie_base_chance=0.,spawn_zombie_night_chance=0.,spawn_skeleton_chance=0.)
    _,s=env.reset(jax.random.PRNGKey(20261019),params);s=s.replace(player_position=jnp.array([20,20]),player_direction=jnp.array(1),player_health=jnp.array(9),is_sleeping=jnp.array(False),
        player_hunger=jnp.array(0.),player_thirst=jnp.array(0.),player_fatigue=jnp.array(0.),player_recover=jnp.array(0.),mob_map=jnp.zeros_like(s.mob_map),
        map=s.map.at[18:23,18:23].set(BlockType.GRASS.value))
    for kind in ('zombies','cows','skeletons'):
        m=getattr(s,kind);m=m.replace(mask=jnp.zeros_like(m.mask),position=jnp.zeros_like(m.position),health=jnp.ones_like(m.health)*5,attack_cooldown=jnp.zeros_like(m.attack_cooldown))
        s=s.replace(**{kind:m})
    # Behind the faced cell: DO cannot directly attack this inactive zombie.
    s=s.replace(zombies=s.zombies.replace(position=s.zombies.position.at[0].set(jnp.array([20,21]))))
    key=jax.random.PRNGKey(7);local={}
    for action in (Action.NOOP.value,Action.DO.value):
        t=GL.do_action(key,s,jnp.array(action),env.static_env_params)
        local[str(action)]={k:np.array(getattr(t,k).mask).tolist() for k in ('zombies','cows','skeletons')}
    assert not any(local['0']['zombies']) and all(local['5']['zombies'])
    assert not any(local['0']['cows']) and all(local['5']['cows'])
    assert not any(local['0']['skeletons']) and all(local['5']['skeletons'])
    @jax.jit
    def step(key,action):return GL.craftax_step(key,s,action,params,env.static_env_params)[0]
    paired={}
    for action in (0,5):
        t=step(key,jnp.array(action));paired[str(action)]=dict(health=int(t.player_health),zombie_mask=np.array(t.zombies.mask).tolist(),zombie_position=np.array(t.zombies.position).tolist())
    assert paired['0']['health']==9 and paired['5']['health']==7
    p=load(BASE/'panel.pt');f=load(DIAG/'replayed_truth.pt')['facts'];rates={}
    awake=f['visible'][:,:-1,1520]<.5
    for kind in ('zombies','cows','skeletons'):
        mask=f[kind+'_mask'];pos=f[kind+'_position'];health=f[kind+'_health'];activation=~mask[:,:-1]&mask[:,1:]
        # At DO, positive-health inactive slots become active before mob movement. Despawn uses the old position.
        dist=(pos[:,:-1]-f['position'][:,1:,None]).abs().sum(-1)
        expected=(p['actions'][:,:,None]==5)&awake[:,:,None]&~mask[:,:-1]&(health[:,:-1]>0)&(dist<env.default_params.mob_despawn_distance)
        assert bool((mask[:,1:]|~expected).all()),kind
        # A reactivated positive-health slot cannot be replaced by the later spawner while active.
        jumps=(pos[:,1:]-pos[:,:-1]).abs().sum(-1);assert bool(((jumps<=1)|~expected).all()),kind
        rates[kind]={}
        for name,sl in (('all_31',slice(None)),('future_16',slice(15,31))):
            x=activation[:,sl];react=expected[:,sl]
            rates[kind][name]=dict(activations=int(x.sum()),DO_reactivations=int(react.sum()),reactivation_episodes=int(react.flatten(1).any(-1).sum()),
                visible_reactivations=int((react & ((pos[:,1:]-f['position'][:,1:,None]).abs()<=torch.tensor([3,4])).all(-1)[:,sl]).sum()))
    source=pins([Path(__file__),HERE/'ARRIVAL_AMENDMENT.md',Path(GL.__file__),BASE/'panel.pt',DIAG/'replayed_truth.pt'])
    write(OUT/'simulator_mask.json',dict(complete=True,source_behavior='DO replaces all mob masks by health>0 before movement/despawn/spawn',
        CPU_only=True,spawn_disabled=True,local_do_action=local,paired_full_step=paired,recorded=rates,source_sha256=source))
    print(json.dumps(dict(control=paired,recorded=rates),indent=2),flush=True)

if __name__=='__main__':run()
