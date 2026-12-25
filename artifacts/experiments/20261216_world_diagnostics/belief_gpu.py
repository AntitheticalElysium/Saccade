"""Where does AP1 lose late-game facts that its percept holds? (GPU; AP1 world 1 and P1.5, checkpoint 10.)

S1.2's probe (s1.belief_probe, two seeds, train-400 -> DEV) on four feature levels of the same frames, for both
worlds, with uniform look histories (AP1's gap persists with uniform looks, 20261216_s1_dissection):
- current percept: S1's control_current_percept features;
- belief input: the embedding Mamba consumes (s1.embed's output);
- belief before the percept (bp) and after it (b), as S1.2's belief probe.
The first level where AP1 falls below P1.5 on make_iron_pickaxe, collect_iron, collect_diamond and the wood and
iron-pickaxe counts locates the loss: the percept, its projection into Mamba, or Mamba's own state.
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import json
from pathlib import Path

import numpy as np
import torch

from saccade import model as M, train as T
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
WORLDS = {"AP1": T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt",
          "P1.5": T.ROOT / "artifacts/experiments/20261116_p15/run/ckpt_10.pt"}
ACH = {"place_stone": 10, "make_stone_pickaxe": 13, "collect_iron": 18, "collect_diamond": 19, "make_iron_pickaxe": 20}
HUD = {"health": 0, "food": 1, "wood": 4, "stone": 5, "iron": 7, "stone_pickaxe": 11, "iron_pickaxe": 12}
EMBED = S.embed


def encode(model, L, cfg):
    kept = []

    def embed(*a, **kw):
        e = EMBED(*a, **kw)
        kept.append(e[0].float().cpu())
        return e

    S.embed = embed
    try:
        enc = S.encode(model, L, cfg, None, retain=False)
    finally:
        S.embed = EMBED
    assert len(kept) == len(enc)
    for r, e in zip(enc, kept):
        r["emb"] = e.half()
    return enc


def world(name, path, Ltr, Ldv):
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(S.DEV)
    split = T.D.load_split(cfg)
    T.set_reward_values(model, split["train"])
    if cfg.get("memory"):
        T.set_location(model, cfg)
    model.load_state_dict(ck["model"])
    model.eval().requires_grad_(False)
    enc_tr, enc_dv = encode(model, Ltr, cfg), encode(model, Ldv, cfg)
    del model
    torch.cuda.empty_cache()
    ep = lambda enc: np.concatenate([np.full(len(r["p"]), e) for e, r in enumerate(enc)])
    first = lambda enc: np.concatenate([np.r_[True, np.zeros(len(r["p"]) - 1, bool)] for r in enc])
    Ftr, Fdv = S.frame_features(enc_tr), S.frame_features(enc_dv)
    cur = Ftr.shape[1] - 17
    levels = {"current percept": (Ftr[:, :cur], Fdv[:, :cur]),
              "belief input": tuple(torch.cat([r["emb"] for r in enc]) for enc in (enc_tr, enc_dv)),
              "belief before percept": tuple(torch.cat([r["bp"] for r in enc]) for enc in (enc_tr, enc_dv)),
              "belief after percept": tuple(torch.cat([r["b"] for r in enc]) for enc in (enc_tr, enc_dv))}
    Ytr, Ydv = S.belief_targets(Ltr), S.belief_targets(Ldv)
    out = {}
    for level, (Xt, Xd) in levels.items():
        runs = [S.belief_probe(Xt, Ytr, ep(enc_tr), Xd, Ydv, ep(enc_dv), s, None, first(enc_tr), first(enc_dv)) for s in (0, 1)]
        out[level] = {"width": int(Xt.shape[1]),
                      "achievement_ap": {k: float(np.mean([r["achievements"][i]["ap"] for r in runs])) for k, i in ACH.items()},
                      "mean_achievement_ap": float(np.mean([[a["ap"] for a in r["achievements"]] for r in runs])),
                      "hud_exact": {k: float(np.mean([r["hud_exact"][i]["est"] for r in runs])) for k, i in HUD.items()}}
        print(name, level, json.dumps(out[level]), flush=True)
    del enc_tr, enc_dv, Ftr, Fdv, levels
    gc.collect()
    return out


def main():
    Ltr = dict(np.load(S.LABELS / "s0_train400_labels.npz"))
    Ldv = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:
        Ltr, Ldv = S.first_episodes(Ltr, 12), S.first_episodes(Ldv, 3)
    res = {name: world(name, path, Ltr, Ldv) for name, path in WORLDS.items()}
    (HERE / ("belief_smoke.json" if smoke else "belief_gpu.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
