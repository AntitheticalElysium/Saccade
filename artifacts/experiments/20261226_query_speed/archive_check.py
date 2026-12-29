"""Do the rare historical action discrepancies occur on repeated unmodified evaluations?
The windows were selected because they disagreed. Never estimate prevalence from this test.
"""
import sys, json, numpy as np, time
from contextlib import ExitStack
from base import M, TR, WORLD, BASE, torch, DIR
from records import load
import exam as E
import anatomy as A

@torch.no_grad()
def main(tag):
    pin=tag=='pinned'
    if pin: TR.pin_kernels()
    controls=json.loads((DIR/f'alignment_{WORLD}.json').read_text())
    targets={(int(r['i']),int(r['a'])) for group in controls.values() for r in group['low_windows']}
    m,cfg,w=E.load(BASE/'ckpt_02.pt')
    every=E.games(cfg)
    chosen=np.linspace(0,len(every)-1,48).astype(int)
    initial=M.M0(cfg).denoiser.place.fields.view.state_dict()
    tape=load(WORLD,2,'how-motor')
    old=tape['rows']
    new=np.load(DIR/'run'/f'basis_{WORLD}.npz')
    latest=new['rows']
    pairs=['as it is','first key','without round 3']
    cols=['as is','all','drop3']
    rows=[]
    beginning=time.monotonic()
    with TR.autocast(E.DEV,cfg):
        for idx in range(0,48,2):
            theme=chosen[idx:idx+2]
            tests=[(i,t)for i,t in sorted(targets)if i in theme]
            if not tests:continue
            two=[E.lived(m,cfg,every[i],int(i))for i in theme]
            store=E.lanes(m.denoiser.place,[s for _,s in two])
            store.rekey(w.fields,store.world.shape[1])
            for i,a in tests:
                lane=int(np.flatnonzero(theme==i)[0])
                life=two[lane][0]
                win=E.Window(m,cfg,life,store,lane,a)
                at=np.flatnonzero((old[:,0]==i)&(old[:,1]>=a+8)&(old[:,1]<a+64))
                assert np.array_equal(latest[at,:4],old[at,:4]) and len(at)==56
                got=[]
                for j,condition in enumerate(pairs):
                    with ExitStack() as s:
                        if j==1:s.enter_context(A.key(w.fields,initial))
                        if j==2:
                            unit=list(w.motor.asks.values())[2]
                            hook=unit.register_forward_hook(lambda m,x,y:m.back(y.new_zeros(*y.shape[:-1],m.back.in_features)).to(y.dtype))
                            s.callback(hook.remove)
                        logits=w.motor(w.fields,store,win.seen,None,draw=torch.Generator(E.DEV).manual_seed(a),whose=torch.tensor([lane],device=E.DEV))[0][0,8:].float()
                        logp=logits.log_softmax(-1).cpu().numpy()
                        choice=logp.argmax(-1)
                        target=old[at,3].astype(int)
                        keep=target<logp.shape[1];valid=at[keep]
                        score=logp[keep,target[keep]]
                        u=4+list(tape['names']).index(condition)
                        v=4+list(new['arms']).index(cols[j])
                        archive=old[at,u+len(tape['names'])]
                        recent=latest[at,v+len(new['arms'])]
                        got.append(dict(case=condition,factual_changed=int((archive!=recent).sum()),
                            old=int((choice!=archive).sum()),recent=int((choice!=recent).sum()),valid=int(keep.sum()),
                            old_error=float(abs(score-old[valid,u]).sum()),recent_error=float(abs(score-latest[valid,v]).sum()),
                            predictions=choice.tolist()))
                rows.append(dict(i=i,a=a,cases=got))
            print(theme,len(rows),round(time.monotonic()-beginning,2),flush=True)
            del two,store,life,win
    totals={label:sum(c[label]for v in rows for c in v['cases'])for label in ['old','recent','old_error','recent_error','valid','factual_changed']}
    print(totals)
    (DIR/f'archive_{WORLD}_{tag}.json').write_text(json.dumps(dict(tag=tag,measurements=rows,totals=totals),indent=1)+'\n')

if __name__=='__main__':main(sys.argv[1])
