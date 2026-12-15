"""Fixed TRAIN-AUDIT continuation curves; never a DEV model-selection gate."""
from context_world import *
import argparse
import direct_model as DM
import audit_s5_direct as A5
@torch.no_grad()
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',required=True);p.add_argument('--update',type=int,required=True);a=p.parse_args()
    c=settings();data=load(OUT/'data.pt');token=np.memmap(POOL/'tokens.f16',mode='r',dtype=np.float16,shape=tuple(data['shape']));labels=load(POOL/'labels.pt')
    g=torch.Generator().manual_seed(2026101930);ix=data['audit_rows'][torch.randperm(len(data['audit_rows']),generator=g)[:128]]
    tape=dict(rows=ix.reshape(8,16),starts=torch.randint(49,(8,4),generator=g));path=OUT/f'training/s{a.seed}_{a.arm}/pi_u{a.update:04d}.pt'
    w=world(a.seed,path).eval();before=digest(w);sc=A5.load_scroll();results={}
    for cap in ('short15','long63'):
        ng=torch.Generator().manual_seed(2026101931);zs=[]
        for u in range(8):
            for m in range(4):
                fr,ac=batch(token,labels,tape,u,m,cap);n=DM.draw_noise((4,16),ng)[0].cuda();_,z=losses(w,fr,ac,n,c,sc);zs.append(z)
        results[cap]={k:sum(z[k] for z in zs)/len(zs) for k in zs[0]}
    assert digest(w)==before
    write(OUT/f'training/s{a.seed}_{a.arm}/audit_u{a.update:04d}.json',dict(complete=True,TRAIN_AUDIT_previously_seen_by_parent=True,rows=128,target_transitions=1920,
        results=results,source_sha256=pins([*sources(),Path(__file__),path,OUT/'data.pt'])))
    print(json.dumps(dict(stage='TRAIN_AUDIT',seed=a.seed,arm=a.arm,update=a.update,results=results)),flush=True)
if __name__=='__main__':run()
