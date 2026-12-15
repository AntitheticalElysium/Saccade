"""Fixed head-fit curves on TRAIN-AUDIT, not DEV model selection."""
from train_gpu import *
@torch.no_grad()
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',required=True);p.add_argument('--update',type=int,required=True);a=p.parse_args();settings()
    tape,meta,frames,act,_=data(a.seed);ix=torch.where(torch.tensor(np.asarray(tape['split'])=='AUDIT'))[0];g=torch.Generator().manual_seed(2026102010)
    ix=ix[torch.randperm(len(ix),generator=g)[:512]];path=OUT/f'training/s{a.seed}_{a.arm}/head_u{a.update:05d}.pt';net=Head(a.seed).cuda().eval();net.load_state_dict(load(path)['head']);before=digest(net)
    num=0.;mass=0.
    for idx in ix.split(32):
        def t(k):return torch.from_numpy(np.array(frames[k][idx.numpy()])).float().cuda()
        cur,after,b,ha=t('current'),t('after'),t('belief'),t('action_belief');target=(t('successor')-after)/meta['scale'];wt=tape['weight'][idx].float().cuda()
        loss=objective(net,a.arm,(cur,after,b,ha,act[idx].cuda()),target,wt,g);num+=float(loss*wt.sum());mass+=float(wt.sum())
    assert digest(net)==before
    report=dict(complete=True,seed=a.seed,arm=a.arm,update=a.update,TRAIN_AUDIT_draws=len(ix),world_parent_saw_AUDIT=True,weighted_objective=num/mass,
        objective_is_arm_specific=True,source_sha256=pins([*identities(),Path(__file__),HERE/'train_gpu.py',path,OUT/f'features_s{a.seed}.json',ORI/'train_tape.pt']))
    write(OUT/f'training/s{a.seed}_{a.arm}/audit_u{a.update:05d}.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':run()
