"""Prospective exploratory followthrough; old failed gate is preserved, not overridden."""
import copy
from types import SimpleNamespace
from common import *
from d4mj.train import optimizer
BASE=OUT
OUT=BASE/'corrected_followthrough'

CFG=SimpleNamespace(learning_rate=1e-4,weight_decay=.01,betas=(.9,.999),optimizer_eps=1e-8)
def opt_for(m,h):return optimizer([m,h],CFG,exclude_vectors=False)
def cpu_state(m):return {n:p.detach().cpu().clone() for n,p in m.state_dict().items()}
def rng_state(g):return dict(sampler=g.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s,g):g.set_state(s['sampler']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state_all(s['cuda'])

def run(mechanics_only=False):
    settings();assert torch.cuda.is_available()
    reference=json.loads((BASE/'reference/result.json').read_text());assert reference['complete'] and not reference['gate_pass'] and reference['qualified_total']==7488
    # FOLLOWTHROUGH_PROTOCOL.md explicitly preserves the old failed calibration; no fabricated pass.
    d=load(BASE/'targets.pt');cal=load(OUT/'calibration.pt');fit=torch.where(cal['fit'])[0]
    assert all(d['roots'][i]['split']=='fit' for i in fit.tolist())
    support=cal['support'].flatten().cuda();skill=cal['skill'].flatten().cuda();V=d['V'].cuda()
    mean=cal['mean'].cuda();scale=cal['scale'].cuda()
    src=pins([HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),BASE/'reference/result.json',OUT/'calibration.pt',OUT/'calibration.json',BASE/'reference/calibration.pt',BASE/'targets.pt',ROOT/'d4mj/train.py',ROOT/'d4mj/mamba_recurrence.py',*PARENTS.values()])
    parents_sha={str(s):sha(p) for s,p in PARENTS.items()}
    def predict(m,h,rr,aa):
        b,hb=belief(m,d['context'][rr].cuda().float(),d['past'][rr].cuda(),aa.cuda())
        return mean+scale*h(head_inputs(b,hb,d['tail'][rr].cuda())).float()
    def sample(g,count):return fit[torch.randint(len(fit),(count,),generator=g)],torch.randint(17,(count,),generator=g)
    def target(rr,aa):return d['y'][rr,aa].float().cuda()
    def parameters(m,h):return [p for module in (m,h) for p in module.parameters() if p.requires_grad]
    def step(m,h,opt,rr,aa,update,selected=None):
        opt.zero_grad(set_to_none=True);errs=[];losses=[]
        for r,a in zip(rr.split(4),aa.split(4)):
            with torch.autocast('cuda',dtype=torch.bfloat16):p=predict(m,h,r,a)
            error=(p-target(r,a)).square()
            loss=(error/V).mean() if selected is None else error.flatten(1)[:,selected].mean()/skill[selected]
            (loss*(len(r)/len(rr))).backward();losses.append(float(loss.detach())*len(r)/len(rr))
            ref=cal['pred_full'][r,a].float().cuda();referr=(ref-target(r,a)).square()
            errs.append((error.detach()-referr).mean(0))
        norms=torch.nn.utils.clip_grad_norm_(parameters(m,h),1.,error_if_nonfinite=True)
        for group in opt.param_groups:group['lr']=1e-4*min(1,(update+1)/100)
        opt.step()
        return sum(losses),torch.stack(errs).mean(0).flatten(),float(norms)
    # Mechanics on disposable copies; parents are immutable. Resume must reproduce the same update.
    torch.manual_seed(SEED+30);m=world(1).cuda().eval();h=FutureHead().cuda();g=torch.Generator().manual_seed(SEED+31)
    rr,aa=sample(g,2);x=d['context'][rr].cuda().float();a=d['past'][rr].cuda();qa=aa.cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        b,hb=belief(m,x,a,qa)
        seq=torch.cat((x,torch.randn_like(x[:,:1])),1);ac=torch.cat((a,qa[:,None],torch.full_like(qa[:,None],16)),1)
        bb,hh=m.backbone_full(seq,ac)
        leak=float((b-bb[:,14]).abs().max());assert leak==0 and torch.equal(hb,hh[:,14])
    opt=opt_for(m,h);step(m,h,opt,rr,aa,0)
    startstate=dict(world=cpu_state(m),head=cpu_state(h),optimizer=copy.deepcopy(opt.state_dict()),rng=rng_state(g))
    loss1,_,gn=step(m,h,opt,rr,aa,1)
    grad_names={n:float(p.grad.float().norm()) for n,p in m.named_parameters() if p.grad is not None}
    assert grad_names['embed.weight']>0 and any('mix.' in n and v>0 for n,v in grad_names.items())
    end1=cpu_state(m);head1=cpu_state(h)
    m2=world(1).cuda().eval();h2=FutureHead().cuda();m2.load_state_dict(startstate['world']);h2.load_state_dict(startstate['head']);o2=opt_for(m2,h2);o2.load_state_dict(startstate['optimizer']);restore_rng(startstate['rng'],g)
    loss2,_,_=step(m2,h2,o2,rr,aa,1)
    maxdiff=max(float((end1[n].float()-p.cpu().float()).abs().max()) for n,p in m2.state_dict().items())
    maxdiff=max(maxdiff,max(float((head1[n].float()-p.cpu().float()).abs().max()) for n,p in h2.state_dict().items()))
    assert maxdiff<=1e-7 and abs(loss1-loss2)<=1e-6,(maxdiff,loss1,loss2)
    opt_error=max(float((v-o2.state_dict()['state'][k][n]).abs().max()) for k,s in opt.state_dict()['state'].items() for n,v in s.items() if torch.is_tensor(v))
    assert opt_error<=1e-7,opt_error
    no_decay=[n for n,p in m.named_parameters() if p.requires_grad and getattr(p,'_no_weight_decay',False)]
    assert len(no_decay)>0
    mechanics=dict(scratch_updates=3,resume_loss_difference=abs(loss1-loss2),resume_optimizer_maxabs=opt_error,source_sha256=src,causal_future_maxabs=leak,resume_maxabs=maxdiff,backbone_gradient_norms=grad_names,
        preserved_no_decay=no_decay,batch_norm_modules=0,student_head_input='local/partner/action beliefs and blind tail only',parent_sha256=parents_sha)
    write(OUT/'training/mechanics.json',mechanics)
    del m,m2,h,h2,opt,o2;torch.cuda.empty_cache()
    log(stage='followthrough_mechanics_pass',resume_maxabs=maxdiff,resume_optimizer_maxabs=opt_error,causal_maxabs=leak)
    if mechanics_only:return
    monitor_g=torch.Generator().manual_seed(SEED+32);mr,ma=sample(monitor_g,256)
    def monitor(m,h):
        vals=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for rr,aa in zip(mr.split(8),ma.split(8)):
                p=predict(m,h,rr,aa);y=target(rr,aa);ref=cal['pred_full'][rr,aa].float().cuda()
                vals.append(((p-y).square()-(ref-y).square()).sum(0))
        return torch.stack(vals).sum(0).flatten()/len(mr)
    summary={}
    for seed in (1,2):
        warm_path=OUT/f'training/s{seed}_warm.pt'
        if not warm_path.exists():
            torch.manual_seed(SEED+seed+40);m=world(seed).cuda().eval()
            for p in m.parameters():p.requires_grad_(False)
            h=FutureHead().cuda();opt=opt_for(m,h);g=torch.Generator().manual_seed(SEED+seed+50);started=time.monotonic()
            for update in range(200):
                rr,aa=sample(g,16);step(m,h,opt,rr,aa,update)
            save(warm_path,dict(world=cpu_state(m),head=cpu_state(h),seconds=time.monotonic()-started,source_sha256=src))
            del m,h,opt;torch.cuda.empty_cache()
        warm=load(warm_path);assert warm['source_sha256']==src
        for arm in ('simple','regret'):
            path=OUT/f'training/s{seed}_{arm}_resume.pt'
            final=OUT/f'training/s{seed}_{arm}_u1000.pt'
            if final.exists():
                result=load(final);assert result['source_sha256']==src;summary[f's{seed}_{arm}']=result['timing'];continue
            torch.manual_seed(SEED+seed+60);m=world(seed).cuda().eval();h=FutureHead().cuda()
            m.load_state_dict(warm['world']);h.load_state_dict(warm['head']);opt=opt_for(m,h)
            g=torch.Generator().manual_seed(SEED+seed+70);history=[];start_update=0;train_seconds=0.;monitor_seconds=0.
            if path.exists():
                z=load(path);assert z['source_sha256']==src
                m.load_state_dict(z['world']);h.load_state_dict(z['head']);opt.load_state_dict(z['optimizer']);restore_rng(z['rng'],g)
                start_update=z['update'];risk=z['risk'].cuda();history=z['history'];train_seconds=z['timing']['optimizer_seconds'];monitor_seconds=z['timing']['monitor_seconds']
            else:
                t=time.monotonic();risk=monitor(m,h);torch.cuda.synchronize();monitor_seconds+=time.monotonic()-t
            def snapshot(update):
                return dict(head_coordinates='FIT_mean_plus_sqrtV_residual',seed=seed,arm=arm,update=update,world=cpu_state(m),head=cpu_state(h),optimizer=opt.state_dict(),rng=rng_state(g),
                    risk=risk.cpu(),history=history,source_sha256=src,timing=dict(optimizer_seconds=train_seconds,monitor_seconds=monitor_seconds,warmup_seconds=warm['seconds']))
            if start_update==0:save(OUT/f'training/s{seed}_{arm}_u0000.pt',snapshot(0))
            for update in range(start_update,1000):
                chosen=int(torch.where(support,risk/skill.clamp_min(1e-9),-torch.inf).argmax()) if arm=='regret' else None
                rr,aa=sample(g,16);t=time.monotonic();loss,delta,gn=step(m,h,opt,rr,aa,update,chosen)
                torch.cuda.synchronize();train_seconds+=time.monotonic()-t;risk=.95*risk+.05*delta
                if (update+1)%100==0:
                    t=time.monotonic();risk=monitor(m,h);torch.cuda.synchronize();monitor_seconds+=time.monotonic()-t
                    row=dict(update=update+1,loss=loss,grad_norm=gn,selected=chosen,optimizer_seconds=train_seconds,monitor_seconds=monitor_seconds)
                    history.append(row);log(stage='continuation',seed=seed,arm=arm,**row)
                if (update+1)%50==0:save(path,snapshot(update+1))
                if update+1 in (500,1000):save(OUT/f'training/s{seed}_{arm}_u{update+1:04d}.pt',snapshot(update+1))
            summary[f's{seed}_{arm}']=snapshot(1000)['timing']
            del m,h,opt;torch.cuda.empty_cache()
    assert all(sha(p)==parents_sha[str(s)] for s,p in PARENTS.items())
    write(OUT/'training/result.json',dict(complete=True,timing=summary,source_sha256=src,parent_hashes_unchanged=True))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--mechanics-only',action='store_true');args=parser.parse_args()
    run(mechanics_only=args.mechanics_only)
