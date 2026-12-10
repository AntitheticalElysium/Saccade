"""Read cached trajectories only; reuse the exact frozen semantic readers."""
from common import *
import direct_coherence as C
import scroll

def decode(tokens,bank,real):
    z=C.decode(tokens,bank,real)
    z['hud']=C._linear(bank['heads']['hud'],tokens[...,63:81,:].flatten(-2),bank_convention=True)
    return z

def run():
    torch.set_num_threads(4);assert not torch.cuda.is_initialized()
    bank=load(BASE/'snap_bank_readers.pt')
    hp=BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt';real=load(hp)['heads']['real']
    p=load(BASE/'panel.pt');paths=[HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),Path(C.__file__),Path(scroll.__file__),BASE/'panel.pt',BASE/'snap_bank_readers.pt',hp]
    actual=[];mov=[]
    for i in range(0,200,4):
        x=p['tokens'][i:i+4,15:32].float();actual.append(decode(x,bank,real));mov.append(scroll.estimate(x[:,:-1],x[:,1:]))
    obs={k:({r:torch.cat([z[k][r] for z in actual]) for r in actual[0][k]} if isinstance(actual[0][k],dict) else torch.cat([z[k] for z in actual])) for k in actual[0]}
    obs['shift']=torch.cat(mov);old=load(OLD/'targets.pt')['decoded_real']
    assert torch.equal(obs['hud'][...,:4],old['hud'])
    for r in old['mob']:assert torch.equal(obs['mob'][r][...,:3],old['mob'][r])
    save(OUT/'decoded_actual.pt',dict(**obs,source_sha256=pins(paths),actual_cache_parity=True))
    for name in NAMES:
        src=BASE/f'transport/recursion_samples_{name}.pt';source=pins([*paths,src])
        dest=OUT/f'decoded_{name}.pt'
        if dest.exists():assert load(dest)['source_sha256']==source;print(name,'already decoded');continue
        x=load(src);chunks=[];moves=[]
        for i in range(0,200,4):
            now=x[i:i+4].float();chunks.append(decode(now,bank,real))
            root=p['tokens'][i:i+4,None,15:16].float().expand(-1,now.shape[1],-1,-1,-1)
            prev=torch.cat([root,now[:,:,:-1]],2);moves.append(scroll.estimate(prev,now))
        z={k:({r:torch.cat([q[k][r] for q in chunks]) for r in chunks[0][k]} if isinstance(chunks[0][k],dict) else torch.cat([q[k] for q in chunks])) for k in chunks[0]}
        z['shift']=torch.cat(moves);old=load(OLD/f'recursive_{name}.pt')
        assert torch.equal(z['hud'][...,:4],old['hud'])
        for r in old['mob']:assert torch.equal(z['mob'][r][...,:3],old['mob'][r])
        save(dest,dict(**z,source_sha256=source,semantic_cache_parity=True,samples=x.shape[1]))
        print(json.dumps(dict(decoded=name,samples=x.shape[1],all_previous_semantics_exact=True)),flush=True)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
