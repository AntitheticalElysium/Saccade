"""Recover movement/slot facts on existing tapes; validate every visible state."""
from common import *
sys.path.insert(0,str(ROOT/'artifacts/eda'))
import replay as RP
import snap_visible as SV
import jax,jax.numpy as jnp

def facts(s):
    z={'visible':SV.visible(s),'position':s.player_position,'timestep':s.timestep,
       'recover':s.player_recover,'hunger':s.player_hunger,'thirst':s.player_thirst,'fatigue':s.player_fatigue}
    for name in ('zombies','cows','skeletons'):
        m=getattr(s,name)
        for f in ('position','mask','health','attack_cooldown'):z[name+'_'+f]=getattr(m,f)
    return z

@jax.jit
def window(s,keys,actions):
    env,params,*_=RP.env_and_render()
    def body(state,ka):
        _,nxt,_,_,_=env.step(ka[0],state,ka[1],params)
        return nxt,facts(nxt)
    _,seq=jax.lax.scan(body,s,(keys,actions))
    first=facts(s)
    return jax.tree.map(lambda a,b:jnp.concatenate([a[None],b]),first,seq)

def run():
    torch.set_num_threads(4);assert all(d.platform=='cpu' for d in jax.devices())
    p=load(BASE/'panel.pt');v=load(BASE/'snap_visible.pt');assert p['roots']==v['roots']
    sources=pins([HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),Path(RP.__file__),Path(SV.__file__),BASE/'panel.pt',BASE/'snap_visible.pt',RP.STORE/'manifest.json'])
    dest=OUT/'replayed_truth.pt'
    if dest.exists():assert load(dest)['source_sha256']==sources;print('existing complete replay');return
    rows=[];pixel=[];_,_,_,_,render=RP.env_and_render()
    for i,r in enumerate(p['roots']):
        start=r['t']-15;state=RP.advance_to(r['shard'],r['slot'],start)
        fields=RP.episode_fields(r['shard'],r['slot']);assert fields['episode_id']==r['episode_id'] and fields['split']=='dev'
        _,keys=RP._slot_keys(r['shard'],r['slot'])
        seq=window(state,keys[start:start+31],jnp.asarray(p['actions'][i].numpy(),dtype=jnp.int32))
        row={k:torch.from_numpy(np.array(x)) for k,x in seq.items()}
        assert torch.equal(row['visible'],v['visible'][i]),i
        if i in (0,100,199):
            diff=int((torch.from_numpy(np.array(render(state))).int()-fields['observations'][start].int()).abs().max())
            assert diff==0;pixel.append(dict(root=i,frame=start,max_pixel_difference=diff))
        rows.append(row)
        if (i+1)%20==0:print(json.dumps(dict(replayed=i+1,total=len(p['roots']))),flush=True)
    allrows={k:torch.stack([r[k] for r in rows]) for k in rows[0]}
    save(dest,dict(roots=p['roots'],facts=allrows,all_visible_states_exact=True,pixel_checks=pixel,source_sha256=sources))
    print('complete replay',flush=True)
if __name__=='__main__':run()
