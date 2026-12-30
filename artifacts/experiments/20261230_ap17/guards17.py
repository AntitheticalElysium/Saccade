"""Pre-training integration evidence. Only disposable weights and TRAIN walks."""
from startup import *
from dataclasses import fields
import world17 as W
import senses, eye17 as Eye, experience as E, relation17 as S
from saccade import predictive_eye as PE


def norm(grads):
    terms=[x.detach().float().square().sum() for x in grads if x is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def route(loss,orders):
    pars=sum(list(orders.values()),[])
    grad=torch.autograd.grad(loss,pars,retain_graph=True,allow_unused=True)
    def take():
        i=0
        for name,params in orders.items():
            yield name,norm(grad[i:i+len(params)])
            i+=len(params)
    return dict(take())


def simple(live):
    return W.Live(live.book.fork(),live.carry,live.cache,live.record)


@torch.no_grad()
def guard(net,l,t,eye):
    # Newly randomized branch inputs. Denoising at zero signal holds noisy inputs fixed.
    # Only the observations handed to the agent or the archive can change.
    cut=P+21
    def answers(s,history,mode="normal"):
        state=simple(history)
        a=W.forward(net,s,state,8902,test=mode)
        with TR.autocast(DEV,net.cfg):
            gen=W.dice(730)
            z=tuple(torch.randn(x.shape,device=DEV,generator=gen) for x in a.x0)
            level=torch.zeros_like(s["prev_action"])
            pred=net.denoiser(z,level,s["prev_action"],a.memory,s["fixation"],s["episode"],s["valid"],a.pos,place=a.draw)[0]
            r=torch.arange(len(level),device=DEV)
            tm=torch.full_like(r,cut)
            def take(p): return p[r,tm,None]
            windows,_=Eye.prelook(net,take(a.x0[0]),take(a.x0[2]),take(a.memory[1]),take(a.prior),take(s["prev_action"]),gen)
            key,raw,age=Eye.contents(net,s,history.book,r,tm,100)
        value=eye(windows,key,raw,age)
        return dict(prior=a.prior,temporal=a.pos[...,336:-3],state=a.state,screen=pred,
                    answer=a.draw.reads[0],eye=value,displacement=S.mean(a.now.moments(net.denoiser.place.fields)["where"]))
    real=answers(t,l)
    lab={k:x.clone() for k,x in t.items()}
    lab["frames"][:,cut:]=255-lab["frames"][:,cut:]
    lab["range"][:,cut:]=lab["range"][:,cut:].roll(1,-1)*1.3
    lab["action"][:,cut:]=(lab["action"][:,cut:]+1)%6
    lab["reward"][:,cut:]+=1.
    lab["felt"][:,cut:]*=-1
    noisy=answers(lab,l)
    def err(key,i):
        return float((real[key][:,:i].float()-noisy[key][:,:i].float()).abs().max())
    out={k:err(k,cut+1) for k in ("prior","temporal","screen","answer")}
    out["state"]=err("state",cut-P)
    out["sensitive_state"]=err("state",cut-P+1)
    out["sensitive_next_prior"]=err("prior",cut+2)
    assert max(out[k] for k in ("prior","temporal","screen","answer","state"))==0, out
    assert min(out["sensitive_state"],out["sensitive_next_prior"])>.01
    # The current fixation should not affect pre-look ranking. The center image stays live.
    lab["frames"][:,cut]=t["frames"][:,cut]
    lab["fixation"][:,cut]=(t["fixation"][:,cut]%7)+1
    fixed=answers(lab,l)
    out["prelook"]=float((fixed["eye"]-real["eye"]).abs().max())
    assert out["prelook"]==0.
    # Swap only archived visual fields or deny them. Current images, recorded actions and motion agree.
    for mode in ("moments","shuffle"):
        other=answers(t,l,mode)
        out[mode]=float((other["state"]-real["state"]).abs().max())
        assert out[mode]>0
    # A simulated fresh boundary *within* a block. Intervene in all previous senses.
    reset={k:x.clone() for k,x in t.items()}
    reset["first"][:,cut]=True
    reset["world"][:,cut:]+=1000
    reset["episode"][:,cut:]+=1000*D.LIVES
    reset["ts"][:,cut:]-=reset["ts"][:,cut:cut+1].clone()
    other={k:x.clone() for k,x in reset.items()}
    other["frames"][:,:cut]=255-other["frames"][:,:cut]
    other["felt"][:,:cut]*=-1.
    l2=simple(l)
    l2.book.word.fill_(2.)
    l2.book.notes.fill_(3.)
    left,right=answers(reset,l),answers(other,l2)
    cross={}
    for k in ("state","prior","screen","answer","temporal","eye","displacement"):
        j=0 if k=="eye" else cut-P if k in ("state","displacement") else cut
        cross[k]=float((left[k][:,j:].float()-right[k][:,j:].float()).abs().max())
    assert max(cross.values())==0.,cross
    out["reset"]=cross
    return out


def checks():
    cfg=cfg17()
    split=D.load_split(cfg)
    eps=split["train"][:2]
    net=W.model(cfg)
    TR.set_reward_values(net,split["train"])
    f=net.denoiser.place.fields
    live=W.initial(net,2)
    ledger=torch.zeros(2,CAP,3,device=DEV)
    lesson=Eye.Lesson(cfg,f,small=True)
    opt=W.optimizer(net)
    durations=[]
    for i in range(6):
        t,y=senses.tensors(senses.recorded(eps,i*64))
        f.watching=True
        opt.zero_grad(set_to_none=True)
        W.pace(opt,cfg,1000)
        a=W.forward(net,t,live,i,dual=True)
        z=W.terms(net,a,t,y,ledger,np.array([True,False]),2201,i)
        if i==5:
            q=net.belief.recollection
            who=dict(mixers=list(net.belief.mixers.parameters()),vision=list(net.perception.parameters()),
                     sensing=[net.belief.outcome_in.weight],where=list(net.space.parameters()),
                     **{f"wish{i}":list(m.wish.parameters()) for i,m in enumerate(q.q)},
                     **{f"read{i}":list(m.parameters()) for i,m in enumerate(q.read)},
                     visual_index=[f.view[k].weight for k in ("look","sharp","ray")],
                     values=[q.view.weight],world_questions=list(net.denoiser.place.question.parameters()))
            lesson17=cfg["ap17"]["spatial_weight"]*(z["spatial_before"]+z["spatial_after"])/2.
            costs={"spatial":lesson17,"image":z["g1"],"backbone":sum(TR.groups(z).values())}
            grads={name:route(v,who) for name,v in costs.items()}
            print(grads)
            assert all(value>0. for key,value in grads["spatial"].items() if key!="world_questions")
            assert grads["image"]["where"]>0. and grads["image"]["world_questions"]>0.
            # Scores can change without changing a single sensory input.
            neg=S.teach(net,a.state,a.prior,t,-y,a.refs,-ledger,14,W.dice(i+110))
            assert abs(float(neg[1].detach())-float(z["spatial_after"].detach()))>.001
        loss=W.objective(net,z)
        loss.backward()
        sensors=np.array([[0,20],[1,38]])
        pkt=Eye.packet(net,a,t,live.book,sensors,i,7 if not lesson.ready else 4,check=True)
        lesson.learn([pkt],i)
        gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        f.observe("notes",a.now.notes.detach().float())
        f.publish()
        live.accept(a,t)
        W.put_labels(ledger,t,y)
        print(i,gn)
        del a,z,loss
    eye=norm(p.grad for p in lesson.eye.search.parameters())
    assert eye>0.
    net.eval()
    t,y=senses.tensors(senses.recorded(eps,6*64))
    checks=guard(net,live,t,lesson.eye)
    print(checks)
    save("guards",dict(steps=6,trials="TRAIN only. Warm step sizes on disposable weights.",gradient=grads,
                 eye_query_gradient=eye,credit_order="reversed, same to .005 relative and .001 absolute",
                 checks=checks,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    assert GPU
    with runtime():
        checks()

