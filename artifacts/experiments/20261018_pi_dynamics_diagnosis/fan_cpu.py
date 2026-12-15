"""Extend existing one-step simulator keys; exact labels only, no encoder/model."""
from common import *
sys.path.insert(0,str(ROOT/'artifacts/eda'))
import replay as RP
import snap_visible as SV
import jax,jax.numpy as jnp

def facts(s):
    v=SV.visible(s)
    m=v[1071:1512].reshape(63,7)[:,:3]>0
    m=m.at[31].set(False)
    return dict(mob=m,hud=jnp.concatenate([v[1512:1516],v[1522:1534]])*9,
        position=s.player_position,sleep=s.is_sleeping,
        dead=RP.is_dead(s))

def jfacts(s,params):
    from craftax.craftax_classic.constants import BlockType
    v=SV.visible(s);m=(v[1071:1512].reshape(63,7)[:,:3]>0).at[31].set(False)
    dead=(s.player_health<=0)|(s.map[s.player_position[0],s.player_position[1]]==BlockType.LAVA.value)|(s.timestep>=params.max_timesteps)
    return dict(mob=m,hud=jnp.concatenate([v[1512:1516],v[1522:1534]])*9,position=s.player_position,sleep=s.is_sleeping,dead=dead)

@jax.jit
def fan(state,keys,actions):
    env,params,*_=RP.env_and_render()
    def one(key):
        def body(carry,k):
            s,done=carry;stepkey=jax.lax.cond(k==0,lambda:key,lambda:jax.random.fold_in(key,k))
            _,nxt,_,term,_=env.step(stepkey,s,actions[k],params)
            nxt=jax.tree.map(lambda a,b:jnp.where(done,a,b),s,nxt)
            return (nxt,done|term),jfacts(nxt,params)
        return jax.lax.scan(body,(state,jnp.asarray(False)),jnp.arange(16))[1]
    return jax.vmap(one)(keys)

def run():
    torch.set_num_threads(4);assert all(d.platform=='cpu'for d in jax.devices())
    p=load(BASE/'panel.pt');orig=BASE/'learned_innovation/real_futures';dest=OUT/'simulator_fan.pt'
    import craftax.craftax_classic.game_logic as GL
    sources=pins([HERE/'PROTOCOL.md',HERE/'FAN_AMENDMENT.md',HERE/'common.py',Path(__file__),Path(RP.__file__),Path(SV.__file__),Path(GL.__file__),BASE/'panel.pt',orig/'fan.pt',orig/'contract.json',RP.STORE/'manifest.json'])
    if dest.exists():assert load(dest)['source_sha256']==sources;print('existing complete fan');return
    rows=[];hashes=[]
    for i,r in enumerate(p['roots']):
        oldpath=orig/f'root_{i:03d}.pt';old=load(oldpath);assert old['root']==r and old['action']==int(p['actions'][i,15])
        state=RP.advance_to(r['shard'],r['slot'],r['t']);keys=jnp.asarray(old['keys'].numpy())
        out=fan(state,keys,jnp.asarray(p['actions'][i,15:31].numpy(),dtype=jnp.int32))
        z={k:torch.from_numpy(np.array(x))for k,x in out.items()}
        assert torch.equal(z['mob'][:,0],old['layouts'][...,:3].bool()),i
        assert torch.equal(z['hud'][:,0,:4],old['hud']),i
        assert torch.equal(z['position'][:,0],old['player_position']),i
        rows.append(z);hashes.append(sha(oldpath))
        if (i+1)%20==0:print(json.dumps(dict(extended_fan_roots=i+1,total=200,branches_per_root=32)),flush=True)
    save(dest,dict(roots=p['roots'],facts={k:torch.stack([r[k]for r in rows])for k in rows[0]},
        H1_all_fields_exact=True,original_root_sha256=hashes,source_sha256=sources))
    print('complete simulator fan',flush=True)
if __name__=='__main__':run()
