"""Extend the opened panel's recorded context, with exact replay/pixel checks."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('MPLCONFIGDIR','/tmp/pi-memory-eval-mpl')
from common import *
sys.path.insert(0,str(ROOT/'artifacts/eda'))
import replay as RP
import snap_visible as SV
import jax,jax.numpy as jnp
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer
from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_AGENT
raw_render=jax.jit(make_craftax_pixel_renderer(int(BLOCK_PIXEL_SIZE_AGENT)))

@jax.jit
def replay_window(state,keys,actions):
    env,params,_,_,render=RP.env_and_render()
    def facts(s):return dict(visible=SV.visible(s),position=s.player_position,timestep=s.timestep,hunger=s.player_hunger,
        thirst=s.player_thirst,fatigue=s.player_fatigue,recover=s.player_recover,rgb=render(s))
    def body(s,ka):
        _,nxt,_,_,_=env.step(ka[0],s,ka[1],params)
        return nxt,facts(nxt)
    first=facts(state);_,tail=jax.lax.scan(body,state,(keys,actions))
    return jax.tree.map(lambda a,b:jnp.concatenate([a[None],b]),first,tail)

def run():
    torch.set_num_threads(4);assert all(x.platform=='cpu' for x in jax.devices());p=load(BASE/'panel.pt');old=load(DIAG/'replayed_truth.pt')
    ix=[i for i,r in enumerate(p['roots']) if r['t']>=62];assert len(ix)==145;roots=[p['roots'][i] for i in ix]
    import craftax.craftax_classic.game_logic as GL
    src=pins([HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',HERE/'RENDER_EXECUTION_AMENDMENT.md',HERE/'common.py',Path(__file__),Path(RP.__file__),Path(SV.__file__),Path(GL.__file__),
        BASE/'panel.pt',DIAG/'replayed_truth.pt',RP.STORE/'manifest.json']);dest=OUT/'evaluation/frames_truth.pt'
    if dest.exists():assert load(dest)['source_sha256']==src;print('evaluation replay already complete');return
    rows={};actions={};rgb={}
    for order,j in enumerate(sorted(range(len(ix)),key=lambda j:(roots[j]['shard'],roots[j]['slot']))):
        i=ix[j];r=roots[j];path=OUT/f'evaluation/root_{j:03d}.pt'
        if path.exists():
            z=load(path);assert z['source_sha256']==src and z['root']==r
            rows[j]=z['facts'];actions[j]=z['actions'];rgb[j]=z['rgb'];continue
        start=r['t']-62;end=r['t']+17;fields=RP.episode_fields(r['shard'],r['slot'])
        assert fields['episode_id']==r['episode_id'] and fields['split']=='dev';fr=fields['observations'][start:end];ac=fields['actions_taken'][start:end-1].long()
        assert fr.shape==(79,63,63,3) and ac.shape==(78,) and torch.equal(ac[47:],p['actions'][i])
        state=RP.advance_to(r['shard'],r['slot'],start);_,keys=RP._slot_keys(r['shard'],r['slot'])
        seq=replay_window(state,keys[start:end-1],jnp.asarray(ac.numpy(),dtype=jnp.int32));z={k:torch.from_numpy(np.array(x)) for k,x in seq.items()}
        scan_rgb=z.pop('rgb');delta=(scan_rgb.int()-fr.int()).abs();diff=int(delta.max());bad=torch.where(delta.flatten(1).amax(1)>0)[0]
        rounding=[]
        if len(bad):
            _,_,_,_,single=RP.env_and_render()
            for q in bad.tolist():
                state_q=RP.advance_to(r['shard'],r['slot'],start+q);rr=torch.from_numpy(np.array(single(state_q)))
                if not torch.equal(rr,fr[q]):
                    dd=(rr.int()-fr[q].int()).abs();mask=dd>0;raw=torch.from_numpy(np.array(raw_render(state_q)))[mask].double()
                    half=raw.floor()+.5;assert int(dd.max())==1 and bool(((raw-half).abs()<=1e-4).all()),(j,q,'non-rounding RGB mismatch')
                    assert bool(((fr[q][mask].double()==raw.floor())|(fr[q][mask].double()==raw.ceil())).all())
                    rounding.append(dict(frame=q,channels=int(mask.sum()),max_half_distance=float((raw-half).abs().max())))
        for k in z:assert torch.equal(z[k][47:],old['facts'][k][i]),(j,k,'old overlap mismatch')
        save(path,dict(root=r,facts=z,actions=ac,rgb=fr,scan_pixel_maxdiff=diff,independently_verified_frames=bad.tolist(),half_integer_rounding=rounding,recorded_rgb_used=True,source_sha256=src));rows[j]=z;actions[j]=ac;rgb[j]=fr
        if order==0 or (order+1)%10==0:print(json.dumps(dict(stage='extended_panel_replay',done=order+1,total=len(ix),overlap_exact=True,pixel_maxdiff=diff)),flush=True)
    facts={k:torch.stack([rows[j][k] for j in range(len(ix))]) for k in rows[0]};save(dest,dict(complete=True,indices=ix,roots=roots,rgb=torch.stack([rgb[j] for j in range(len(ix))]),
        actions=torch.stack([actions[j] for j in range(len(ix))]),facts=facts,all_existing_overlap_exact=True,pixel_check='exact or independently verified half-integer rounding <=1; recorded RGB used',source_sha256=src))
    details=[load(OUT/f'evaluation/root_{j:03d}.pt') for j in range(len(ix))]
    write(OUT/'evaluation/replay.json',dict(complete=True,roots=len(ix),episodes=len({r['episode_id'] for r in roots}),all_overlap_exact=True,recorded_rgb_used=True,
        scan_mismatched_roots=sum(bool(z['scan_pixel_maxdiff']) for z in details),independent_half_integer_cases=[dict(root=j,**a) for j,z in enumerate(details) for a in z['half_integer_rounding']],source_sha256=src))
    print('extended evaluation replay complete',flush=True);assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
