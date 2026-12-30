"""Reference checks before optimisation. None of these tensors become a trained model."""
from objective_base import *
import lesson30 as L,trial30 as A30
from copy import deepcopy


def proof():
    torch.manual_seed(1830)
    net=W.model(cfg17())
    s=net.space
    b=torch.randn(2,63,256,device=DEV,requires_grad=True)
    refs=torch.randn(2,63,14,256,device=DEV,requires_grad=True)
    y=torch.randn(2,63,14,3,device=DEV)
    age=torch.randint(1,601,(2,63,14),device=DEV)
    with TR.autocast(DEV,net.cfg):
        baseline=s(b,refs,age)
        p,out,h,z=L.components(net,b,refs,age,y)
        assert torch.equal(baseline,out)
        torch.testing.assert_close((p["joint"]+p["angle"])/3,S.nll(out,y),rtol=0,atol=0)
        assert torch.equal(p["joint"],p["private"])
    pars=[b,refs,*s.parameters()]
    def grad(a):
        raw=torch.autograd.grad(a.mean(),pars,allow_unused=True,retain_graph=True)
        assert raw[1] is None
        return [x if x is not None else torch.zeros_like(k) for x,k in zip(raw,pars)]
    gm=grad(p["mse"])
    base=grad(p["joint"])
    gs=grad(p["private"])
    final=grad(A30.GAIN*p["mse"]+p["private"]+p["angle"])
    main=grad(A30.GAIN*p["mse"]+p["angle"])
    for i,(a,c) in enumerate(zip(main,final)):
        if i<len(main)-2:
            assert torch.equal(a,c)
            assert gs[i].abs().sum()==0
        else:
            assert torch.equal(a[:4],c[:4]) and torch.equal(c[4:],base[i][4:])
            assert not gs[i][:4].any() and gs[i][4:].abs().sum()>0
    assert gm[0].abs().sum()>0
    original=s.out[-1]
    # Changing confidence alone leaves the controlled location derivative invariant.
    with torch.no_grad():
        original.bias[4:6].add_(1.5)
    with TR.autocast(DEV,net.cfg):
        altered,post,_,_=L.components(net,b,refs,age,y)
    assert torch.equal(out[...,:4],post[...,:4])
    affected=grad(altered["joint"])
    invariant=grad(altered["mse"])
    assert all(torch.equal(a,c) for a,c in zip(gm,invariant))
    assert not torch.equal(base[0],affected[0])
    measures=dict(samples=int(age.numel()),max_activation=float((baseline-out).detach().abs().max()),
                  private_shared_grad=float(norm(gs[:-2])),old_dispersion_gradient=float(norm(base[-2:])),
                  dispersion_grad_to_private=float(norm(gs[-2:])),mean_grad=float(norm(gm[:-2])),
                  changed_confidence_delta=float((base[0]-affected[0]).float().norm()),
                  scaled_input_drift=float((gm[0]-invariant[0]).norm()))
    if not GPU:
        # Float32 pressure in native output coordinates. Is the angular argument the same?
        raw=torch.tensor([[0.,0.,.0001,0.,0.,0.,0.],[0.,0.,1.,0.,0.,0.,0.],[0.,0.,6.,0.,0.,0.,0.]],requires_grad=True)
        gold=torch.tensor([[0.,0.,.5*math.pi]]*3)
        arr=S.pack(raw)
        loss=S.nll(arr,gold,True)[1]
        g=torch.autograd.grad(loss.sum(),raw)[0]
        measures["tangent_raw"]=g[:,3].tolist()
        measures["angle_pressure"]=arr[...,7].expm1().detach().tolist()
        torch.testing.assert_close(g[:,3],-(1.+raw[:,2].square()).sqrt())
    print(measures)
    report("proof_"+DEV.type,measures)


def verify(mode="split"):
    import verify_resume as v
    folder=OR/mode
    with patch.object(v,"RUN",folder),patch.object(v,"save",lambda key,data:report(mode+"_"+key,data)):
        v.compare()
    q=json.loads((O/"original_prefix.json").read_text())
    same=json.loads((O/(mode+"_resume.json")).read_text())
    if mode=="split":
        assert q["fingerprint"]==same["signature"]
    first=json.loads((folder/"dry/train.jsonl").read_text().splitlines()[0])
    baseline=q["rows"][0]
    for name in baseline:
        if name not in ("gn","lr","grad","spatial_after","spatial_before","seconds","gpu_gib","rss_gib"):
            assert baseline[name]==first[name],name
    for i,tag in enumerate(("spatial_before","spatial_after")):
        assert abs(first["objective_readout"][i][0]-baseline[tag])<1.e-5,(tag,first["objective_readout"][i][0],baseline[tag])
    print("All input-dependent first-step terms matched. Recovery verified.")


if __name__=="__main__":
    if len(sys.argv)==1:
        proof()
    else:
        verify(sys.argv[1])

