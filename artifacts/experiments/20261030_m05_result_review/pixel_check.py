"""Read-only triangulation of M0.5 token readouts through its own pixel decoder.

Declared before execution: reproduce production samples for drink, wood, table at
base/final with the original seeds/batches. Check saved token readings exactly.
Decode REAL and GENERATED glimpses with the checkpoint's existing reconstruction
head. A nearest-raw-pixel-template HUD readout is interpretable only where its
accuracy on reconstructed REAL targets is >=.99; this initial successor-only
screen is insufficient by itself. pixel_qualification.py also checks absent
inputs and all non-target values, and supersedes its qualification.
No model weights, fixations, sampler, training data or objective are changed.
The pixel decoder is another learned readout, not independent ground truth.
"""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

E = importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.evaluate")
M, TR, S, D, EV, IN = E.M, E.TR, E.S, E.D, E.EV, E.IN
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261030_m05_guided_fovea"


def readers(label):
    rr = torch.load(SRC / "eval" / f"{label}_readers.pt", weights_only=False, map_location="cpu")["readers"]
    def mlp(r):
        w = r["state_dict"]
        net = nn.Sequential(nn.Linear(w["0.weight"].shape[1], w["0.weight"].shape[0]), nn.GELU(),
                            nn.Linear(w["2.weight"].shape[1], w["2.weight"].shape[0])).to(E.DEV)
        net.load_state_dict(w); net.eval()
        return {**r, "net": net}
    return {"p": rr["p"], "g": {(k.split("@")[0], int(k.split("@")[1])): mlp(r) for k,r in rr["g"].items()},
            "table_g": mlp(rr["table_g"]), "table_p": mlp(rr["table_p"])}


@torch.no_grad()
def decode(model, cfg, gg, vv, fix):
    out = []
    for j in range(0,len(gg),256):
        g, v = gg[j:j+256].to(E.DEV).float(), vv[j:j+256].to(E.DEV).float()
        cells = M.window(fix[j:j+256].to(E.DEV))
        with TR.autocast(E.DEV,cfg):
            mean, _ = model.pixels(model.tsp.reconstruct(g, v, cells), v, cells)
        out.append(((mean.float().clamp(-1,1)+1)*127.5).cpu().numpy())
    return np.concatenate(out)


def main():
    torch.set_num_threads(6)
    r = json.loads((SRC / "eval/results.json").read_text())
    L = dict(np.load(EV.ROOT / "artifacts/eda/s0/s0_dev_labels.npz"))
    eps = S.episodes(L)
    rows, _ = E.rows_of(L, [{"p": range(int(t)+1)} for t in L["ep_T"]], E.N)
    rule = {int(k): tuple(v) for k,v in json.loads((E.PM.HERE / "map.json").read_text())["rule"].items()}
    report = {}
    for label in ("base","guided_1500"):
        model,cfg,_ = E.load(r["checkpoints"][label]["path"])
        enc = EV.encode_with(model,L,cfg,E.PM.window_of_state(L,rule))
        rd = readers(label)
        hm,tm = E.CAT.hud_means(L,enc), E.CAT.table_means(L,enc)
        report[label] = {}
        for kind in ("drink","wood","table"):
            gen = torch.Generator(device=E.DEV).manual_seed(EV.SEEDS[kind]+100)
            o = E.CAT.run(model,enc,L,rows[kind],kind,hm,tm,cfg,gen,heun=False,keep=True)
            info = EV.row_info(kind,rows[kind],L)
            oc = E.outcomes(o,rows[kind],info,enc,rd,kind,"guided",L)
            saved = dict(np.load(SRC / "eval" / f"{label}_guided_{kind}.npz"))
            exact = {k: bool(np.array_equal(oc[k],saved[k])) for k in oc}
            differing = {k:int(np.count_nonzero(oc[k]!=saved[k])) for k in oc}
            print(label,kind,"saved-reading differences",differing,flush=True)
            for k in ("use","eligible","start","end","observed","recorded","real_read","real_unreadable","real_correct"):
                assert exact[k], (label,kind,k)
            idx = o["row_ctx"]
            fx = torch.stack([enc[rows[kind][i][0]]["fix"][rows[kind][i][1]] for i in idx])
            cells = M.window(fx).numpy()
            target = np.array([info[i][0] for i in idx])
            slot = (cells==target[:,None]).argmax(1)
            gr = torch.stack([enc[rows[kind][i][0]]["g"][rows[kind][i][1]] for i in idx])
            vr = torch.stack([enc[rows[kind][i][0]]["v"][rows[kind][i][1]] for i in idx])
            pix_real = decode(model,cfg,gr,vr,fx)
            pix_gen = decode(model,cfg,torch.as_tensor(o["gen_g"]),torch.as_tensor(o["gen_v"]),fx)
            raw=[]
            for i in idx[::2]:
                e,t=rows[kind][i][:2]
                frames=D.RP.episode_fields(eps[e].shard,eps[e].slot)["observations"][t:t+1]
                raw.append(M.cell_pixels(M.crop(frames,enc[e]["fix"][t:t+1])).numpy()[0])
            raw=np.repeat(np.array(raw),2,axis=0)
            ar=np.arange(len(idx))
            rt,gt,rawt=pix_real[ar,slot],pix_gen[ar,slot],raw[ar,slot]
            dest={"all_token_readings_reproduced":all(exact.values()), "saved_reading_differences":differing}
            export={**oc,"ctx":idx,"raw":rawt,"reconstructed_real":rt,"reconstructed_generated":gt,"slot":slot,
                    "generated_g":o["gen_g"],"generated_v":o["gen_v"],"generated_p":o["gen_p"]}
            if kind!="table":
                # Templates from actual rendered dev targets; descriptive cross-readout check, not a new benchmark.
                classes=np.unique(oc["observed"])
                means=np.stack([rawt[oc["observed"]==c].mean(0) for c in classes])
                read=lambda x:classes[((x[:,None]-means[None])**2).mean(-1).argmin(1)]
                pp_raw,pp_real,pp_gen=read(rawt),read(rt),read(gt)
                export.update(pixel_read=pp_gen,pixel_real_read=pp_real,pixel_raw_read=pp_raw)
                for group,gm in E.groups(kind,oc["start"]).items():
                    m=oc["eligible"]&gm
                    real_acc=float((pp_real[m]==oc["observed"][m]).mean())
                    dest[group]={"n":int(m.sum()),"raw_accuracy":float((pp_raw[m]==oc["observed"][m]).mean()),
                        "real_reconstruction_accuracy":real_acc,"successor_only_screen":real_acc>=.99,
                        "generated_target_read":float((pp_gen[m]==oc["end"][m]).mean()),
                        "generated_copy_read":float((pp_gen[m]==oc["start"][m]).mean()),
                        "agreement_with_accepted_token_reader":float((pp_gen[m&oc["readable"]]==oc["read"][m&oc["readable"]]).mean())}
                export.update(classes=classes,templates=means)
            np.savez_compressed(HERE / f"pixels_{label}_{kind}.npz",**export)
            report[label][kind]=dest
            (HERE/"pixel_check.json").write_text(json.dumps(report,indent=2))
            print(label,kind,json.dumps(dest),flush=True)
        del model,enc,rd
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
