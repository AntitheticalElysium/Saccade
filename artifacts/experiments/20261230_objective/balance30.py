"""Contingent second position rule. No change to the trained forward program.
See BALANCE.md, checked by gate() before the first optimizer step.
"""
from objective_base import *
import lesson30 as L, trial30 as Trial, calibrate30 as Probe
import shutil


def gate():
    p=O/"split"/"against_original.json"
    score=json.loads(p.read_text())
    w=score["poor"]
    sensor=json.loads((J/"instrument.json").read_text())["step_poor"]["age.256.instrument.m"]["mean"]
    local=[w[f"difference.age.{k}.post.m"] for k in (1,4)]
    clear=any(i["mean"]>.01 and i["lo"]>0 for i in local)
    guard=any(score["visual"][f"ratio.{q}.own.error"]["mean"]>1.05 for q in ("ordinary","hidden"))
    remote=w["trial.age.256.post.m"]["mean"]
    relative=w["difference.age.256.post.m"]["hi"]<0
    assert remote>sensor and (clear or (guard and relative))
    return dict(compared=digest(p),misses_motion=remote>sensor,local_harm=clear,visual_harm=guard,remote_gain=relative)


def metric(pred,y):
    return torch.linalg.vector_norm(pred[...,:2]-y[...,:2],dim=-1)


def rule(gain,stats,mode):
    assert mode=="distance"
    def change(net,state,prior,t,truth,refdata,pasttruth,n,rng):
        lag,ref,y,ok=L.targets(t,truth,refdata,pasttruth,n,rng)
        out=[]
        for b in (prior[:,P:],state):
            z,p,h,raw=L.components(net,b,ref,lag,y,extra=False)
            cost=metric(p,y)
            out.append(L.reduce(gain*cost+z["private"]+z["angle"],ok))
            stats.append(torch.stack([L.reduce(v.detach(),ok) for v in
                                      (z["joint"]+z["angle"],z["joint"],z["angle"],cost)]))
        return out
    return change


def calibrate():
    decision=gate()
    net=original(0).eval().requires_grad_(False)
    eps=D.load_split(cfg17())["train"][:24]
    before=json.loads((O/"calibration.json").read_text())
    assert before["walks"]==[e.key for e in eps]
    rows=[]
    for i in range(12):
        mode=("poor","good","clean")[i%3]
        for j,t,y,live,ledger,seed in Probe.history(net,eps[2*i:2*i+2],i,mode):
            if j not in Probe.DATES:continue
            with torch.no_grad():
                a=W.forward(net,t,live,seed)
                lag,refs,target,ok=L.targets(t,y,a.refs,ledger,14,rng(seed+110))
            p=[a.prior[:,P:].detach().requires_grad_(),a.state.detach().requires_grad_()]
            with TR.autocast(DEV,net.cfg):
                v=[L.components(net,x,refs,lag,target) for x in p]
                cmp={name:sum(L.reduce(z[0][name],ok) for z in v)/2 for name in ("mse","center")}
                cmp["distance"]=sum(L.reduce(metric(z[1],target),ok) for z in v)/2
                test={key:float(Probe.norm2(val,p)) for key,val in cmp.items()}
            old=before["rows"][len(rows)]
            assert test["mse"]==old["mse"] and test["center"]==old["center"],(i,j,old,test)
            rows.append(dict(stream=i,block=j,**test))
            del p,a,v,cmp
        print(i,len(rows),flush=True)
    total=lambda key:sum(q[key] for q in rows)
    gain=math.sqrt(total("center")/total("distance"))
    report("distance_scale",dict(trigger=decision,gain=gain,rows=rows))
    print("distance",gain,flush=True)


def field(gain):
    x=torch.tensor([[0.,0.],[1.,2.],[5.,-20.],[-.0002,0]],device=DEV,requires_grad=True)
    residual=metric(x,torch.zeros_like(x))
    g=torch.autograd.grad(residual.sum(),x)[0]
    torch.testing.assert_close(g.norm(dim=-1),torch.tensor([0.,1.,1.,1.],device=DEV))
    cfg=cfg17()
    net=W.model(cfg)
    stage=torch.randn(3,256,device=DEV,requires_grad=True)
    ref=torch.randn(3,14,256,device=DEV)
    y=torch.randn(3,14,3,device=DEV)
    with TR.autocast(DEV,cfg):
        costs,p,_,_=L.components(net,stage,ref,torch.ones((3,14),device=DEV),y)
        plain=gain*metric(p,y)+costs["angle"]
        a=torch.autograd.grad(plain.sum(),stage,retain_graph=True)[0]
        b=torch.autograd.grad((plain+costs["private"]).sum(),stage)[0]
        assert torch.equal(a,b) and a.norm()>0
    return dict(equal_influence=True,no_scale_derivative=True)


def identity():
    cfg=cfg17()
    prov=signature(cfg)
    for n in (*Trial.NAMES,"balance30.py","distance_scale.json"):
        prov["source_sha256"][str((O/n).relative_to(ROOT))]=digest(O/n)
    gain=json.loads((O/"distance_scale.json").read_text())["gain"]
    prov["objective"]=dict(name="distance",mean_scale=gain,base=BASE["checkpoints"]["step2500.pt"])
    return cfg,prov,gain


def main():
    assert GPU
    torch.use_deterministic_algorithms(True)
    kind=sys.argv[1]
    assert kind in ("calibrate","dry","resume","pilot")
    decision=gate()
    if kind=="calibrate":
        with runtime():
            calibrate()
        return
    cfg,prov,gain=identity()
    assert decision==json.loads((O/"distance_scale.json").read_text())["trigger"]
    if kind=="pilot":
        ready=json.loads((O/"distance_permission.json").read_text())
        assert ready["signature"]==A.fingerprint(prov) and ready["updates"]==2500 and not ready["full_run"]
        assert shutil.disk_usage(OR).free>6*2**30
    print("distance",kind,A.fingerprint(prov),gain,flush=True)
    with runtime():
        print(field(gain),flush=True)
        with patch.object(Trial,"GAIN",gain),patch.object(L,"objective",rule),Trial.installed("distance"):
            A.run(kind,D.load_split(cfg),cfg,prov)


if __name__=="__main__":
    main()
