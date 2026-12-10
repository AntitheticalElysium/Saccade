"""Frozen, matched execution for common readers; never scores an old emitter."""
from common import *
from encode_gpu import bank_features
BASE=OUT;OUT=BASE/'corrected_followthrough'

def run():
    settings();assert torch.cuda.is_available();t0=time.monotonic()
    tr=json.loads((OUT/'training/result.json').read_text());assert tr['complete']
    d=load(BASE/'targets.pt');ix=torch.tensor([i for i,r in enumerate(d['roots']) if r['split'] in ('fit','audit','dev')]);roots=[d['roots'][i] for i in ix.tolist()]
    src=pins([Path(__file__),HERE/'common.py',HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'FOLLOWTHROUGH_EVAL_DETAILS.md',
        BASE/'targets.pt',OUT/'training/result.json',*PARENTS.values()])
    for seed in (1,2):
        for arm in ('parent','simple','regret'):
            weights=PARENTS[seed] if arm=='parent' else OUT/f'training/s{seed}_{arm}_u1000.pt'
            wh=sha(weights);m=world(seed).cuda().eval()
            if arm!='parent':m.load_state_dict(load(weights)['world'])
            for condition in ('full','latest'):
                path=OUT/f'features/s{seed}_{arm}_{condition}.pt'
                if path.exists():
                    a=load(path);assert a['source_sha256']==src and a['weights_sha256']==wh;continue
                bs=[];hs=[]
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for lo in range(0,len(ix)*17,16):
                        ii=torch.arange(lo,min(lo+16,len(ix)*17));rr=ix[ii//17];aa=ii%17
                        b,h=belief(m,d['context'][rr].cuda().float(),d['past'][rr].cuda(),aa.cuda(),repeat=condition=='latest')
                        bs.append(b.half().cpu());hs.append(h.half().cpu())
                save(path,dict(b=torch.cat(bs).reshape(len(ix),17,81,256),h=torch.cat(hs).reshape(len(ix),17,256),
                    root_indices=ix,roots=roots,weights_sha256=wh,source_sha256=src))
                log(stage='common_features',seed=seed,arm=arm,condition=condition,seconds=time.monotonic()-t0)
            del m;torch.cuda.empty_cache()
    # Direct individual-key squared errors avoid separately rounded FP16 moments.
    targetpath=OUT/'evaluation/future_tests_fp32.pt'
    if not targetpath.exists():
        assert sha(BASE/'bank.pt')==d['bank_sha256']
        bank=load(BASE/'bank.pt');yy=[]
        for r in roots:
            f=load(BASE/f"encoded/{r['id']}.pt")['future']
            yy.append(bank_features(f[:,:,0].cuda(),f[:,:,1].cuda(),bank).cpu())
        ys=torch.stack(yy);assert ys.shape==(len(ix),17,2,5,81,48) and torch.isfinite(ys).all()
        save(targetpath,dict(samples=ys,root_indices=ix,bank_sha256=sha(BASE/'bank.pt'),source_sha256=src))
    write(OUT/'features/result.json',dict(complete=True,seconds=time.monotonic()-t0,roots=len(ix),root_indices=ix.tolist(),source_sha256=src))
    log(stage='feature_extraction_complete',seconds=time.monotonic()-t0)
if __name__=='__main__':run()
