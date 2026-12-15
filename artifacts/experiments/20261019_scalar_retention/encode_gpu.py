"""Shared frozen Raw targets; no semantic/native outcome file is read."""
from common import *
from d4mj.lewm import LeWMEncoder
from d4mj.config import load_recipe

@torch.inference_mode()
def encode(enc,rgb):
    shape=rgb.shape[:-3];x=rgb.reshape(-1,63,63,3);out=[]
    for a in x.split(96):
        z=enc._hidden(a[:,None].cuda())[2]
        out.append(F.layer_norm(z.float(),(192,)).half().cpu())
    return torch.cat(out).reshape(*shape,81,192)

def bank_features(z1,z4,bank):
    # z*: [...,81,192]. Nonlinear spatial/temporal functions precede stochastic averaging.
    p=PARTNER.to(z1.device)
    inputs=[z1,z4,torch.cat((z1,z1[...,p,:]),-1),torch.cat((z4,z4[...,p,:]),-1),torch.cat((z1,z4),-1)]
    out=[]
    for x,w,b in zip(inputs,bank['weights'],bank['phase']):
        out.append((2**.5)*torch.cos(x.float()@w.to(x.device)+b.to(x.device)))
    return torch.stack(out,-3)

def run():
    settings();assert torch.cuda.is_available();start=time.monotonic()
    manifest=json.loads((OUT/'data_manifest.json').read_text());assert manifest['complete']
    panel=load(ROOT/'artifacts/eda/oracle_v1/panel.pt')
    src=pins([HERE/'PROTOCOL.md',HERE/'common.py',HERE/'prepare_cpu.py',Path(__file__),OUT/'data_manifest.json',RAW,ROOT/'d4mj/lewm.py'])
    enc=LeWMEncoder(load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json'));enc.load_state_dict(load(RAW)['modules']['encoder']);enc.freeze().cuda()
    worst=0.;contexts={}
    for i,r in enumerate(manifest['roots']):
        path=OUT/f"encoded/{r['id']}.pt"
        if path.exists():
            z=load(path);assert z['source_sha256']==src
        else:
            fr=load(OUT/f"frames/{r['id']}.pt")
            z=dict(root=r,context=encode(enc,fr['context']),past=fr['past'],future=encode(enc,fr['future']),source_sha256=src)
            save(path,z)
        if r['pool']=='dev':
            diff=float((z['context'].float()-panel['tokens'][r['panel_index'],1:16].float()).abs().max())
            assert diff<=.002,(r,diff,'Raw cache parity');worst=max(worst,diff)
        else:contexts[r['id']]=z['context']
        if i==0 or (i+1)%25==0:log(stage='raw_encoding',done=i+1,total=len(manifest['roots']),seconds=time.monotonic()-start,dev_overlap_maxabs=worst)
    del enc;torch.cuda.empty_cache()
    bankpath=OUT/'bank.pt'
    if bankpath.exists():
        bank=load(bankpath);assert bank['source_sha256']==src
    else:
        g=torch.Generator().manual_seed(SEED+1);cx=torch.stack(list(contexts.values())).float()
        n=4096;ia=torch.randint(len(cx),(n,),generator=g);ib=torch.randint(len(cx),(n,),generator=g)
        ta=torch.randint(15,(n,),generator=g);tb=torch.randint(15,(n,),generator=g);p=torch.randint(81,(n,),generator=g)
        a=cx[ia,ta,p];b=cx[ib,tb,p];ap=cx[ia,ta,PARTNER[p]];bp=cx[ib,tb,PARTNER[p]]
        local=float((a-b).norm(dim=-1).median());pair=float((torch.cat((a,ap),-1)-torch.cat((b,bp),-1)).norm(dim=-1).median())
        assert local>0 and pair>0
        ww=[];bb=[]
        for d,l in [(192,local),(192,local),(384,pair),(384,pair),(384,pair)]:
            w=torch.randn(d,48,generator=g)/torch.tensor([l/8,l/2,2*l]).repeat_interleave(16)[None]
            ww.append(w);bb.append(torch.rand(48,generator=g)*(2*np.pi))
        bank=dict(weights=ww,phase=bb,local_median=local,pair_median=pair,type_names=['local_h1','local_h4','spatial_h1','spatial_h4','temporal_h1_h4'],source_sha256=src)
        save(bankpath,bank)
    vm=[];means=[];sums=[];roots=[];copies=[];pasts=[];tails=[];contexts=[]
    for i,r in enumerate(manifest['roots']):
        z=load(OUT/f"encoded/{r['id']}.pt");f=z['future'];yp=bank_features(f[:,:,0].cuda(),f[:,:,1].cuda(),bank).cpu()
        assert yp.shape==(17,2,5,81,48)
        copy=bank_features(z['context'][-1].cuda(),z['context'][-1].cuda(),bank).cpu()
        means.append(yp.mean(1).half());sums.append(yp.square().mean(1).half());copies.append(copy.half());roots.append(r)
        contexts.append(z['context']);pasts.append(z['past']);tails.append(r['tail'])
    targets=dict(roots=roots,context=torch.stack(contexts),past=torch.stack(pasts),tail=torch.tensor(tails),
                 y=torch.stack(means),y2=torch.stack(sums),copy=torch.stack(copies),bank_sha256=sha(bankpath),source_sha256=src)
    fit=torch.tensor([r['split']=='fit' for r in roots]);assert fit.sum()>0
    y=targets['y'][fit].float();y2=targets['y2'][fit].float();V=(y2.mean((0,1))-y.mean((0,1)).square()).clamp_min(0)
    floor=max(1e-6,1e-4*float(V[V>0].median()));targets['V']=V.clamp_min(floor);targets['V_floor']=floor
    save(OUT/'targets.pt',targets)
    write(OUT/'encoding.json',dict(complete=True,roots=len(roots),dev_overlap_maxabs=worst,bank_count=5*81*48,
         V_definition='FIT individual-key future-test marginal variance',V_floor=floor,seconds=time.monotonic()-start,source_sha256=src))
    log(stage='encoding_complete',roots=len(roots),seconds=time.monotonic()-start,dev_overlap_maxabs=worst)
if __name__=='__main__':run()
