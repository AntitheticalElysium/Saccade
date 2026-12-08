"""Plot saved acquisition history and the learned branch's propensity-weighted window distribution."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from saccade.predictive_eye import TRACE

from .temporal import RUN

N = 49


def read(root, checkpoint, update):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)["fixation_controller"]
    rows = state["trace_rows"]
    ls = []
    for line in (root/"predictive_gaze.jsonl").read_text().splitlines():
        try:
            ls.append(json.loads(line))
        except json.JSONDecodeError:
            break
    consumed = np.r_[0,np.cumsum([x["chunk_frames"] for x in ls])]
    k = int(np.searchsorted(consumed, rows))
    if k >= len(consumed) or consumed[k] != rows:
        raise ValueError("The save does not end at a complete trace chunk")
    baseline = update - k
    segments = {}
    raw = np.memmap(root/"predictive_gaze.bin", dtype=TRACE, mode="r", shape=(rows,))
    for l,t in ((1500,2000),(2000,2500),(2500,3000),(3000,3500)):
        start, stop = l-baseline, t-baseline
        if start < 0 or stop > k:
            continue
        log = ls[start:stop]
        frac = {r["learned_fraction"] for r in log}
        v = {r["served_version"] for r in log}
        if len(frac) != 1 or len(v) != 1:
            raise ValueError("A plotted interval changed policies")
        x = raw[consumed[start]:consumed[stop]]
        f = frac.pop()
        counts = np.bincount(x["window"], minlength=N).reshape(7,7)
        probs = x["probability"].astype(np.float64)
        hist = counts / len(x)
        est = None
        if f:
            # For a selected j with propensity p_j, E[1(j) * q_j / p_j] = E[q_j].
            # q_j is the head-only probability under the observed frame's conditioned history.
            q = ((probs - (1-f)/N) / f).clip(0.,1.)
            est = np.bincount(x["window"], weights=q/probs, minlength=N).reshape(7,7)
            mass = float(est.sum()/len(x))
            est /= est.sum()
        coord = x["window"].astype(int)
        successive = (x["episode"][1:] == x["episode"][:-1]) & (x["time"][1:] == x["time"][:-1] + 1)
        jump = np.hypot(np.diff(coord//7),np.diff(coord%7))[successive]
        top = None if est is None else [dict(row=int(i//7+1),column=int(i%7+1),share=float(est.ravel()[i]))
                                      for i in est.ravel().argsort()[-5:][::-1]]
        segments[f"{l}–{t}"] = dict(rows=len(x), pairs=len(jump), changed=float((jump>0).mean()),
            jump_cells=float(jump.mean()), learned_share=f, served_version=v.pop(), actual=hist.tolist(),
            learned=None if est is None else est.tolist(), learned_top5=top,
            estimated_mass=None if est is None else mass)
    return segments


def draw(report, path):
    fig, ax = plt.subplots(2,len(report), figsize=(12.4, 7.2), layout="constrained")
    fig.set_facecolor("#f9f9fc")
    vmax = [max(np.max(v[k]) for v in report.values() if v[k] is not None)*100 for k in ("actual","learned")]
    for j,(tag,row) in enumerate(report.items()):
        for i,key in enumerate(("actual","learned")):
            a = ax[i,j]
            a.set_xticks(range(7), np.arange(1,8), fontsize=8)
            a.set_yticks(range(7), np.arange(1,8), fontsize=8)
            a.set_xlabel("Window centre column", fontsize=8)
            if j == 0:
                a.set_ylabel(("Actual crop count" if i==0 else "Learned branch estimate") + "\nWindow centre row", fontsize=9)
            if i == 0:
                a.set_title(f"{tag} updates\n{100*row['changed']:.1f}% change on next frame",fontsize=10)
            if row[key] is None:
                a.imshow(np.zeros((7,7)),vmin=0,vmax=vmax[i],cmap="magma")
                a.text(3,3,"Uniform only",ha="center",va="center",color="white",fontsize=10)
            else:
                a.imshow(np.asarray(row[key])*100,vmin=0,vmax=vmax[i],cmap="magma")
            a.set_xticks(np.arange(-.5,7,.999999),minor=True)
            a.set_yticks(np.arange(-.5,7,.999999),minor=True)
            a.grid(which="minor",color="white",alpha=.15,linewidth=.65)
            a.tick_params(which="minor",bottom=False,left=False)
    for i,max_ in enumerate(vmax):
        sm=plt.cm.ScalarMappable(norm=plt.Normalize(0,max_),cmap="magma")
        fig.colorbar(sm,ax=ax[i].tolist(),shrink=.72,label="Share of looks (%)")
    fig.suptitle("Where AP1-P4 looked during training",fontsize=17)
    fig.savefig(path,dpi=145)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--update",type=int,default=3500)
    a=p.parse_args()
    s=read(a.checkpoint.parent,a.checkpoint,a.update)
    dest=RUN/"eye3500"
    (dest/"fixation-trace.json").write_text(json.dumps(s,indent=2)+"\n")
    draw(s,dest/"fixation-trace.png")
    for k,x in s.items():
        print(k,{a:b for a,b in x.items() if a not in ("actual","learned")})


if __name__=="__main__":
    main()
