"""Independent, training-split evidence for input isolation, direction and calibration, prior to training."""
from startup import *
import math, senses, experience as E, relation17 as S
from scipy.stats import multivariate_t,vonmises


def check():
    cfg=cfg17()
    split=D.load_split(cfg)
    eps=split["train"][:6]
    result={}
    src=senses.Walks(cfg,split)
    baseline=D.Streams(src.eps,cfg["data"]["streams"],P,1,None,cfg["data"]["corpora"])
    modes=[]
    for i in range(18):
        x,_=src.next()
        before=baseline.next(T)
        assert all(np.array_equal(x[k],before[k]) for k in x if k not in ("range","felt"))
        assert np.array_equal(x["felt"][...,3:],before["felt"][...,3:])
        modes.extend(senses.select_mode(src.seed,uid) for uid in x["world"][:,P])
    result["splits"]={k:len(v) for k,v in split.items()}
    result["tape_frames"]=18*T*16
    for name,group in split.items():
        keys={e.key for e in group}
        assert len(keys)==len(group) and not keys & {e.key for k,v in split.items() if k!=name for e in v}
    counts=[senses.select_mode(src.seed,q) for q in range(1,2561)]
    result["first_2560_world_visits"]={k:counts.count(k) for k in senses.MODES}

    # Poison all position, extrinsic and point entries other than declared range and measured step.
    # Clear caches and exercise ingestion a second time. Never mutate the recordings.
    old=D.episode_fields
    def poison(ep):
        u=old(ep)
        z=u["geometry"]
        v=torch.full_like(z,float("nan"))
        SP.point(v)[...,3]=SP.point(z)[...,3]
        SP.motion(v)[:]=SP.motion(z)
        return dict(u,geometry=v)
    normal=senses.recorded(eps,320)
    senses.tapes.cache_clear()
    with patch.object(D,"episode_fields",poison):
        bad=senses.recorded(eps,320)
    assert all(np.array_equal(z,bad[0][k]) for k,z in normal[0].items()) and np.array_equal(bad[1],normal[1])
    result["poisoned_world_geometry"]="student and teaching stream identical"
    senses.tapes.cache_clear()

    # Known geometry only in this judge. Transform old measured rays by the actual relative pose.
    # Compare against direct application of the independently stored simulator camera matrices.
    g=torch.stack([D.episode_fields(ep)["geometry"].double() for ep in eps])
    p=torch.from_numpy(senses.reference(SP.motion(g).numpy())).double()
    eye=SP.eye(g)[...,:2]
    fw=F.normalize(SP.view(g)[...,2,:2],dim=-1)
    known=torch.cat((eye,torch.atan2(fw[...,1],fw[...,0])[...,None]),-1)
    calc=S.relative(p,p[:,:1])
    gold=S.relative(known,known[:,:1])
    d=calc-gold
    result["motion_reference_max_m"]=float(d[...,:2].norm(dim=-1).max())
    result["motion_reference_max_rad"]=float(d[...,2].sin().atan2(d[...,2].cos()).abs().max())
    assert result["motion_reference_max_m"]<.001 and result["motion_reference_max_rad"]<1.e-4
    pts=SP.point(g)[:,:-16]
    y=S.relative(p[:,16:],p[:,:-16])
    rel=torch.stack([y[...,0],y[...,1],y[...,2].cos(),y[...,2].sin()],-1)
    xyz=S.body(S.rays("cpu")*pts[...,3:],rel[:,:,None])
    ours=S.screen(xyz)
    gold,w=SP.project(SP.view(g)[:,16:,None],pts[...,:3])
    ok=(gold>0).all(-1)&(gold<9).all(-1)&(w>.25)
    delta=(ours-gold)[ok].norm(dim=-1)
    result["projection"]=dict(n=int(ok.sum()),max=float(delta.max()),mean=float(delta.mean()))
    # The maze camera bobs. The agreed planar head does not estimate this height.
    # Attribute the residual with a scoring-side 3D control. Height never enters the network.
    z=SP.eye(g)[...,2]
    xyz3=xyz.clone()
    xyz3[...,2]+=(z[:,:-16]-z[:,16:])[...,None]
    delta3=(S.screen(xyz3)-gold)[ok].norm(dim=-1)
    result["vertical_control"]={"range_m":float(z.max()-z.min()),"maximum_cells":float(delta3.max()),
                                "planar_p999":float(torch.quantile(delta,.999))}
    print(result)
    assert delta3.max()<.003 and delta.mean()<.001
    # A deliberately wrong direction should not pass.
    wrong=S.screen(S.body(S.rays("cpu")*pts[...,3:],(rel*rel.new_tensor([1,1,1,-1]))[:,:,None]))
    result["wrong_sign_projection_median"]=float((wrong-gold)[ok].norm(dim=-1).median())
    assert result["wrong_sign_projection_median"]>.1
    # Check wrap, correlation and scale of both log densities.
    out=S.pack(torch.randn(30,7,generator=torch.Generator().manual_seed(817)))
    target=torch.randn(30,3,generator=torch.Generator().manual_seed(818))
    score=S.nll(out,target)
    expected=[]
    for q,row in zip(out.numpy(),target.numpy()):
        sx,sy=np.exp(q[4:6])
        c=sx*sy*q[6]
        cov=np.array([[sx*sx,c],[c,sy*sy]])
        xy=multivariate_t.logpdf(row[:2],loc=q[:2],shape=cov,df=5)
        turn=vonmises.logpdf(row[2],np.expm1(q[7]),loc=np.arctan2(q[3],q[2]))
        expected.append(-(xy+turn)/3)
    result["density_max_difference"]=float(np.abs(score.numpy()-expected).max())
    assert result["density_max_difference"]<2.e-5
    with torch.no_grad():
        # Compare factorized enumeration with literal independent sighting expansion.
        net=M.M0(cfg)
        f=E.make_fields(cfg,net.denoiser.place.fields)
        net.denoiser.place.fields=f
        reader=E.Inquiry(cfg,f)
        book=E.blank(net,2,torch.device("cpu"))
        for a in (book.notes,book.look,book.sharp,book.word):
            a[:,:16].normal_()
        book.depth[:,:16].uniform_(.2,50.)
        book.there[:,:16]=torch.rand_like(book.there[:,:16],dtype=torch.float32)>.1
        book.fixation[:,:16]=M.window(torch.randint(1,8,(2,16,2)))
        book.world.fill_(3)
        ts=torch.tensor([13,15])[:,None].expand(-1,P+1)
        t={"world":torch.full_like(ts,3),"ts":ts}
        result["literal"]={}
        for kind in ("normal","moments","shuffle"):
            a=E.complete(f,book,t,reader,kind)
            b=reader.past(E.access(f,book,t,81*14,W_dice(1),kind),ts[:,P])
            d={}
            for key in ("key","what"):
                x=getattr(a,key)[a.born>=0]
                y=getattr(b,key)[b.born>=0]
                d[key]=float((x-y).abs().max())
                torch.testing.assert_close(x,y,atol=3.e-6,rtol=1.e-5)
            d["n"]=int((a.born>=0).sum())
            result["literal"][kind]=d
    result["query_fields"]=[*f.things,*f.moments]
    save("audit",result)
    print(result)


def W_dice(seed):
    return torch.Generator().manual_seed(seed)


if __name__=="__main__":
    assert not GPU
    check()

