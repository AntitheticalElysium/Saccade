"""Saved-state provenance of visible arrivals; no new forks or world calls."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *

def visible(position,camera):
    d=position-camera
    return bool(abs(int(d[0]))<=3 and abs(int(d[1]))<=4 and bool((d!=0).any()))

def run():
    torch.set_num_threads(4);assert not torch.cuda.is_initialized()
    p=load(BASE/'panel.pt');data=load(DIAG/'replayed_truth.pt');f=data['facts'];assert data['all_visible_states_exact'] and p['roots']==data['roots']
    sys.path.insert(0,str(ROOT/'artifacts/eda'));import replay as RP
    _,params,_,_,_=RP.env_and_render();despawn=int(params.mob_despawn_distance)
    import craftax.craftax_classic.game_logic as GL
    source=pins([*implementation(),HERE/'ARRIVAL_AMENDMENT.md',Path(__file__),Path(RP.__file__),Path(GL.__file__),DIAG/'replayed_truth.pt',BASE/'panel.pt'])
    events=[];checks={};cam=f['position'];allrisk=0
    for j,kind in enumerate(('zombies','cows','skeletons')):
        pos=f[kind+'_position'];mask=f[kind+'_mask'];R,T,S=mask.shape
        vis=torch.zeros_like(mask);gen=torch.full_like(mask,-1,dtype=torch.long);birth=torch.full_like(gen,-1);risk=torch.zeros_like(mask)
        reconstructed=torch.zeros(R,T,63,dtype=torch.bool)
        for r in range(R):
            for s in range(S):
                g=-1;born=-1;tainted=False
                for t in range(T):
                    if not mask[r,t,s]:continue
                    new=t==0 or not mask[r,t-1,s] or int((pos[r,t,s]-pos[r,t-1,s]).abs().sum())>1
                    if new:g+=1;born=t;tainted=False
                    elif t>0:
                        # A killed/despawned slot can be reused within the same step. Keep these ambiguous.
                        olddist=int((pos[r,t-1,s]-cam[r,t]).abs().sum())
                        possible_kill=int(p['actions'][r,t-1])==5 and int((pos[r,t-1,s]-cam[r,t-1]).abs().sum())<=1
                        tainted=tainted or olddist>=despawn or possible_kill
                    gen[r,t,s]=g;birth[r,t,s]=born;risk[r,t,s]=tainted
                    if visible(pos[r,t,s],cam[r,t]):
                        vis[r,t,s]=True;d=pos[r,t,s]-cam[r,t]+torch.tensor([3,4]);cell=int(d[0]*9+d[1]);reconstructed[r,t,cell]=True
            seen=set()
            for t in range(16,32):
                for s in range(S):
                    if not vis[r,t,s]:continue
                    g=int(gen[r,t,s]);key=(s,g)
                    if key in seen:continue
                    seen.add(key)
                    same_root=bool(mask[r,15,s]) and int(gen[r,15,s])==g
                    if same_root and bool(vis[r,15,s]):continue
                    in_context=bool((vis[r,1:16,s]&(gen[r,1:16,s]==g)).any())
                    if bool(risk[r,t,s]):origin='ambiguous_slot_reuse'
                    elif same_root:origin='root_active_seen_context' if in_context else 'root_active_unseen_context'
                    else:origin='activated_after_root'
                    bt=int(birth[r,t,s]);mechanism='pre_window_or_root_active'
                    if bt>15:
                        oldmask=bool(mask[r,bt-1,s]);olddist=int((pos[r,bt-1,s]-cam[r,bt]).abs().sum())
                        awake=bool(f['visible'][r,bt-1,1520]<.5)
                        reactivated=(not oldmask and int(p['actions'][r,bt-1])==5 and awake and int(f[kind+'_health'][r,bt-1,s])>0 and olddist<despawn)
                        mechanism='DO_reactivation' if reactivated else ('spawn_replacement' if oldmask else 'spawn')
                    if int(birth[r,t,s])==t:entry='activation_step'
                    else:
                        before=visible(pos[r,t-1,s],cam[r,t-1]);camera=visible(pos[r,t-1,s],cam[r,t]);motion=visible(pos[r,t,s],cam[r,t-1])
                        if before:entry='already_visible_after_root'
                        elif camera and motion:entry='camera_or_motion_sufficient'
                        elif camera:entry='camera_sufficient'
                        elif motion:entry='mob_motion_sufficient'
                        else:entry='camera_and_motion_jointly_needed'
                    last=torch.where(vis[r,1:16,s]&(gen[r,1:16,s]==g))[0]
                    events.append(dict(root=r,episode_id=p['roots'][r]['episode_id'],kind=kind,slot=s,generation=g,depth=t-15,
                        birth_depth=int(birth[r,t,s])-15,origin=origin,entry=entry,context_last_seen_age=15-(int(last[-1])+1) if len(last) else None,
                        activation_mechanism=mechanism,
                        type_absent_at_root=not bool(p['layouts'][r,15,:,j].any())))
        assert torch.equal(reconstructed,p['layouts'][...,j].bool()),(kind,'slot visibility does not match exact labels')
        checks[kind]=dict(slot_visibility_exact=True,active_frame_slots=int(mask.sum()),identity_risk_frame_slots=int((mask&risk).sum()))
        allrisk+=int((mask&risk).sum())
    def summarize(rows):
        return dict(events=len(rows),episodes=len({r['root'] for r in rows}),
            origins={k:dict(events=sum(r['origin']==k for r in rows),episodes=len({r['root'] for r in rows if r['origin']==k})) for k in ('root_active_seen_context','root_active_unseen_context','activated_after_root','ambiguous_slot_reuse')},
            entry={k:sum(r['entry']==k for r in rows) for k in sorted({r['entry'] for r in rows})},
            activation_mechanisms={k:sum(r['activation_mechanism']==k for r in rows) for k in sorted({r['activation_mechanism'] for r in rows})},
            depths={str(h):sum(r['depth']==h for r in rows) for h in range(1,17)},
            last_seen_age={str(h):sum(r['context_last_seen_age']==h and r['origin']=='root_active_seen_context' for r in rows) for h in range(1,15)})
    report=dict(complete=True,all_visible_labels_exact=True,mob_despawn_distance=despawn,checks=checks,
        by_kind={k:{q:summarize([r for r in events if r['kind']==k and (q=='all' or r['type_absent_at_root'])]) for q in ('all','type_absent_at_root')} for k in ('zombies','cows','skeletons')},source_sha256=source)
    write(OUT/'arrival_provenance.json',report);save(OUT/'arrival_rows.pt',dict(rows=events,source_sha256=source));print(json.dumps(report['by_kind'],indent=2),flush=True)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
