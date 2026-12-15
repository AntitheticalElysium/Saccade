"""Qualify the alternate pixel readout against BOTH sides of each transition.

Successful target frames omit value zero. Include rendered prior states, then
check the decoder on zero-valued real glimpses too. No parameter fitting.
"""
import json
import numpy as np
import torch

from .pixel_check import E,EV,M,TR,S,D,HERE,SRC,decode


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    L=dict(np.load(EV.ROOT/"artifacts/eda/s0/s0_dev_labels.npz"))
    rows,_=E.rows_of(L,[{"p":range(int(t)+1)} for t in L["ep_T"]],E.N)
    eps=S.episodes(L)
    off=np.r_[0,np.cumsum(L["ep_T"]+1)]
    rule={int(k):tuple(v) for k,v in json.loads((E.PM.HERE/"map.json").read_text())["rule"].items()}
    W=E.PM.window_of_state(L,rule)
    source=json.loads((SRC/"eval/results.json").read_text())
    report={}
    for label in ("base","guided_1500"):
        model,cfg,_=E.load(source["checkpoints"][label]["path"])
        report[label]={}
        for kind,cell in (("drink",65),("wood",68)):
            z=dict(np.load(HERE/f"pixels_{label}_{kind}.npz"))
            # One prior zero example per original context (no duplicated noise draws).
            ix=np.flatnonzero(z["eligible"] & (z["start"]==0))[::2]
            frames=[];fx=[];raw_zero=[]
            for j in ix:
                e,t=rows[kind][z["ctx"][j]][:2]
                f=D.RP.episode_fields(eps[e].shard,eps[e].slot)["observations"][t-1]
                fix=W[off[e]+t-1]
                assert fix[0]>=0 and cell in M.window(torch.as_tensor(fix.astype(np.int64))).tolist()
                frames.append(f);fx.append(fix)
                raw_zero.append(f[(cell//9)*7:(cell//9+1)*7,(cell%9)*7:(cell%9+1)*7].numpy().reshape(-1))
            fx=torch.as_tensor(np.array(fx).astype(np.int64))
            zero_out=[]
            for a in range(0,len(frames),128):
                fs=torch.stack(frames[a:a+128]).to(E.DEV)
                fix=fx[a:a+128].to(E.DEV)
                with TR.autocast(E.DEV,cfg):
                    p=model.perception(fs,fix)
                zero_out.append(decode(model,cfg,p.g.cpu(),p.v.cpu(),fix.cpu())[np.arange(len(fs)),(M.window(fix).cpu().numpy()==cell).argmax(1)])
            rec_zero=np.concatenate(zero_out)
            vals=np.r_[z["observed"],np.zeros(len(raw_zero),int)]
            raw=np.concatenate([z["raw"],np.array(raw_zero)])
            classes=np.unique(vals)
            means=np.stack([raw[vals==v].mean(0) for v in classes])
            read=lambda p:classes[((p[:,None]-means[None])**2).mean(-1).argmin(1)]
            pr,pg,pz=read(z["reconstructed_real"]),read(z["reconstructed_generated"]),read(rec_zero)
            allm=z["eligible"]
            full_acc=float((pr[allm]==z["observed"][allm]).mean())
            d={"template_values":classes.tolist(),"zero_real_samples":len(raw_zero),"zero_real_accuracy":float((pz==0).mean()),
               "all_real_successor_exact_accuracy":full_acc,
               "qualified_for_exact_values":bool(full_acc>=.99 and (pz==0).mean()>=.99),
               "qualified_for_binary_presence":bool(((pr[allm]>0)==(z["observed"][allm]>0)).mean()>=.99 and (pz==0).mean()>=.99),
               "zero_raw_accuracy":float((read(np.array(raw_zero))==0).mean())}
            for group,gm in E.groups(kind,z["start"]).items():
                m=z["eligible"]&gm
                acc=float((pr[m]==z["observed"][m]).mean())
                d[group]={"real_successor_accuracy":acc,
                    "qualified_for_exact_transition":bool(full_acc>=.99 and (pz==0).mean()>=.99),
                    "generated_binary_presence":float((pg[m]>0).mean()),
                    "token_accepted_binary_presence":float((z["readable"]&(z["read"]>0))[m].mean()),
                    "real_decoded_values":{int(v):int(n) for v,n in zip(*np.unique(pr[m],return_counts=True))},
                    "generated_decoded_values":{int(v):int(n) for v,n in zip(*np.unique(pg[m],return_counts=True))},
                    "raw_to_reconstructed_mse":float(((z["raw"][m]-z["reconstructed_real"][m])**2).mean())}
            report[label][kind]=d
            np.savez_compressed(HERE/f"qualified_pixels_{label}_{kind}.npz",ctx=z["ctx"],eligible=z["eligible"],start=z["start"],end=z["end"],
                                pixel_read=pg,pixel_real_read=pr,pixel_zero_read=pz,zero_reconstruction=rec_zero,raw_zero=np.array(raw_zero),
                                raw=z["raw"],reconstructed_real=z["reconstructed_real"],reconstructed_generated=z["reconstructed_generated"],
                                classes=classes,templates=means)
            print(label,kind,json.dumps(d),flush=True)
        del model
        torch.cuda.empty_cache()
        (HERE/"pixel_qualification.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
