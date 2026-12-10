"""Exact CPU forks, independently randomized keys; no label-based root selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4')
from common import *
sys.path.insert(0,str(ROOT/'artifacts/eda'))
import replay as RP
import snap_visible as SV
import jax, jax.numpy as jnp
from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_AGENT
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer
raw_render=jax.jit(make_craftax_pixel_renderer(int(BLOCK_PIXEL_SIZE_AGENT)))

def native(s):
    return jnp.asarray([s.player_health,s.player_food,s.player_drink,s.player_energy,
        s.player_hunger,s.player_thirst,s.player_fatigue,s.player_recover,
        s.inventory.wood,s.inventory.stone,s.inventory.coal,s.inventory.iron,
        s.inventory.diamond,s.inventory.sapling,s.achievements.sum(),s.zombies.mask.sum(),
        s.skeletons.mask.sum(),s.cows.mask.sum(),s.player_position[0],s.player_position[1],s.light_level])
NAMES=['health','food','drink','energy','hunger','thirst','fatigue','recover','wood','stone','coal','iron',
       'diamond','sapling','achievements','n_zombies','n_skeletons','n_cows','row','column','light']

@jax.jit
def forks(state,keys,actions):
    env,params,_,_,frame=RP.env_and_render()
    def one(kk,aa):
        def step(carry,ka):
            s,dead=carry
            _,nxt,r,done,_=env.step(ka[0],s,ka[1],params)
            nxt=jax.tree.map(lambda x,y:jnp.where(dead,x,y),s,nxt)
            r=jnp.where(dead,0.,r);dead=dead|done
            return (nxt,dead),(nxt,r,dead)
        _,(states,rewards,dead)=jax.lax.scan(step,(state,jnp.array(False)),(kk,aa))
        states=jax.tree.map(lambda x:x[jnp.asarray([0,3])],states)
        return jax.vmap(frame)(states),jax.vmap(native)(states),jax.vmap(SV.visible)(states),rewards,dead
    return jax.vmap(one)(keys,actions)

def run():
    settings();assert all(x.platform=='cpu' for x in jax.devices())
    selected=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/paired_ids.json';panelpath=ROOT/'artifacts/eda/oracle_v1/panel.pt'
    src=pins([HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),Path(RP.__file__),Path(SV.__file__),RP.STORE/'manifest.json',selected,panelpath])
    ids=json.loads(selected.read_text())['train'];panel=load(panelpath)
    roots=[];excluded=[]
    for i,r0 in enumerate(ids):
        r=dict(r0);f=RP.episode_fields(r['shard'],r['slot']);assert f['split']=='train'
        if r['t']<14:excluded.append(dict(**r,reason='short_context'));continue
        r.update(id=f'train_{i:04d}',episode_id=f['episode_id'],pool='train')
        n=episode_number(r['episode_id'])%10;r['split']='fit' if n<6 else 'cal' if n<8 else 'audit'
        r['fold']=episode_number(r['episode_id'])%3
        r['half']=(episode_number(r['episode_id'])//10)%2
        roots.append(r)
    for i,r0 in enumerate(panel['roots']):
        r=dict(r0);f=RP.episode_fields(r['shard'],r['slot']);assert f['split']=='dev' and f['episode_id']==r['episode_id'] and r['t']>=14
        r.update(id=f'dev_{i:03d}',pool='dev',split='dev',panel_index=i,fold=-1,half=-1);roots.append(r)
    rng=np.random.default_rng(SEED)
    for r in roots:
        r['tail']=rng.integers(0,17,3).tolist();r['key_seed']=int(rng.integers(1,2**30))
    sentinels=[r['id'] for r in roots if r['pool']=='train'][:8]
    done=[];beg=time.monotonic();oldfiles={}
    for k,r in enumerate(roots):
        dest=OUT/f"frames/{r['id']}.pt"
        if dest.exists():
            z=load(dest);assert z['source_sha256']==src and z['root']==r;done.append(r);continue
        state=RP.advance_to(r['shard'],r['slot'],r['t']);assert not RP.is_dead(state),(r,'dead root')
        fields=RP.episode_fields(r['shard'],r['slot']);stored=fields['observations'][r['t']]
        rendered=torch.from_numpy(np.array(RP.env_and_render()[4](state)))
        delta=(rendered.int()-stored.int()).abs();rounding=None
        if delta.max()>0:
            mask=delta>0;raw=torch.from_numpy(np.array(raw_render(state)))[mask].double()
            assert int(delta.max())==1 and bool(((raw-raw.floor()-.5).abs()<=1e-4).all()),(r,'nonrounding root')
            assert bool(((stored[mask].double()==raw.floor())|(stored[mask].double()==raw.ceil())).all())
            rounding=dict(channels=int(mask.sum()),max_half_distance=float((raw-raw.floor()-.5).abs().max()))
        sentinel=False
        if r['id'] in sentinels:
            p=ROOT/r['file']
            if str(p) not in oldfiles:oldfiles[str(p)]=load(p)
            old=oldfiles[str(p)][r['index']]
            for a in range(17):
                _,ns,rw,de,_=RP.env_and_render()[3](jax.random.PRNGKey(7),state,jnp.asarray(a))
                assert abs(float(rw)-float(old['reward'][a]))<1e-6
                assert float(ns.player_health-state.player_health)==float(old['health'][a])
                assert RP.is_dead(ns)==bool(old['dead'][a])
            sentinel=True
        keys=jax.random.split(jax.random.PRNGKey(r['key_seed']),2*4).reshape(2,4,2)
        # Common random numbers across first actions, independent between the two key sequences.
        kk=jnp.tile(keys[None],(17,1,1,1)).reshape(34,4,2)
        aa=jnp.concatenate([jnp.repeat(jnp.arange(17),2)[:,None],jnp.tile(jnp.asarray(r['tail'])[None],(34,1))],1)
        rgb,stats,visible,reward,dead=forks(state,kk,aa)
        def cpu(x):return torch.from_numpy(np.array(x)).reshape(17,2,*x.shape[1:])
        context=fields['observations'][r['t']-14:r['t']+1].clone()
        past=fields['actions_taken'][r['t']-14:r['t']].long().clone()
        assert context.shape==(15,63,63,3) and past.shape==(14,)
        z=dict(root=r,context=context,past=past,future=cpu(rgb),rounding=rounding,sentinel_checked=sentinel,source_sha256=src)
        # No evaluation-only outcome is stored in a reference/backbone-readable file.
        save(OUT/f"native/{r['id']}.pt",dict(root=r,names=NAMES,base=torch.from_numpy(np.array(native(state))),
            base_visible=torch.from_numpy(np.array(SV.visible(state))),stats=cpu(stats),visible=cpu(visible),reward=cpu(reward),dead=cpu(dead),source_sha256=src))
        save(dest,z);done.append(r)
        if k==0 or (k+1)%10==0:log(stage='forks',done=k+1,total=len(roots),seconds=time.monotonic()-beg,rounding=rounding)
    assert len(done)==len(roots) and not torch.cuda.is_initialized()
    train_ep={r['episode_id'] for r in roots if r['pool']=='train'};dev_ep={r['episode_id'] for r in roots if r['pool']=='dev'};assert train_ep.isdisjoint(dev_ep)
    counts={s:sum(r['split']==s for r in roots) for s in ('fit','cal','audit','dev')}
    write(OUT/'data_manifest.json',dict(complete=True,roots=roots,excluded=excluded,counts=counts,train_episodes=len(train_ep),dev_episodes=len(dev_ep),source_sha256=src,elapsed_seconds=time.monotonic()-beg))
    log(stage='forks_complete',counts=counts,seconds=time.monotonic()-beg)
if __name__=='__main__':run()
