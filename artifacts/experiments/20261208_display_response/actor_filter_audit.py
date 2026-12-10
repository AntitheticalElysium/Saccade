"""Paired display-only continuity comparisons on frozen latents and factual controls."""
import argparse
from collections import Counter
import json

import numpy as np
import torch

from .bench import variant, tracks, xy
from .confirm import models, score
from .online import MODE
from .samples import OUT, T
from .teleport_attribution import NAMES, contact_checks, summary


def compare(k,label,reader,nets,modes,tiles):
    data=torch.load(OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False,mmap=True)
    if label=="dream":
        data["pair"]=torch.load(OUT/f"long{k}.pt",map_location="cpu",weights_only=True)["pair"]
    score(data,reader,*nets)
    shown={MODE:variant(MODE,data,reader)}
    for m in modes[1:]:
        if "_bridge" in m:
            from .render_bridge import RenderBridge
            bridge=RenderBridge(tiles,hold=int(m[-1]),player="_ghost" not in m,
                                limit=48 if "_short" in m else 0 if "_hold" in m else np.inf)
            shown[m]=[bridge.step(r) for r in shown[MODE]]
        elif "_evidence" in m:
            from .display_recovery import Recovery
            recovery=Recovery()
            shown[m]=[recovery.step(r,lambda:data["evidence"][t]) for t,r in enumerate(shown[MODE])]
        else:
            shown[m]=variant(m,data,reader)
    base=np.array([r["phase"]==0 for r in shown[MODE]])
    out={}
    for m, rows in shown.items():
        positions=np.asarray([xy(r) for r in rows])
        phase=np.array([r["phase"] for r in rows])
        scared=np.array([bool(r["frightened"]) for r in rows])
        a,_=summary(positions,phase,scared,data["evidence"],case=k)
        report=tracks(rows,None,data["truth"] if label=="real" else None,data["phase"])
        both=base & (phase==0)
        report["shared_active"]=int(both.sum())
        report["shared_missing_pac"]=int((both & ~np.isfinite(positions[:,0,0])).sum())
        report["shared_missing_ghosts"]=int((both[:,None] & ~np.isfinite(positions[:,1:,0])).sum())
        for name in NAMES:
            for metric in ("return","return_to_player","short_return","consecutive_jump"):
                report[f"{name}_{metric}"]=a[name][metric]
        for name,counts in contact_checks(positions,phase,scared,data["evidence"]).items():
            for metric in ("returns_within_10_active","returns_within_10_phase_or_fright"):
                report[f"{name}_{metric}"]=counts[metric]
        out[m]=report
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--modes",nargs="+",default=["evidence"])
    p.add_argument("--holdout",action="store_true")
    args=p.parse_args()
    modes=[MODE]+[MODE+"_"+suffix for suffix in args.modes]
    reader=T.PLAY.load_reader(T.READER)
    nets=models()
    tiles=None
    if any("_bridge" in m for m in modes):
        remake=T.PLAY.Remake(1,0)
        try:
            tiles=remake.tiles
        finally:
            remake.close()
    result={}
    for label in ("dream","real"):
        tallies={m:Counter() for m in modes}
        result[label]={}
        for k in (range(6,10) if args.holdout else range(6)):
            result[label][k]=compare(k,label,reader,nets,modes,tiles)
            for m,row in result[label][k].items():
                tallies[m].update(row)
            print(label,k,flush=True)
        print(label,json.dumps(tallies),flush=True)
    (OUT/f"actor_filter_{args.tag}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
