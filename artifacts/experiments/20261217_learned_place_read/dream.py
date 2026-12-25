"""Dream panel for the learned place read, on Codex's 192 full-life starts (20261216_aw1_readouts: starts.py, roll.py,
dream_stats.py). The dream follows the RECORDED displacement ("sensed" in 20261216_ap1_integration/dream.advance), so
the two runs differ only in the place read; same seeds, same published eye, same command sequence.

    python -m artifacts.experiments.20261217_learned_place_read.dream starts learned   # rebuild starts (CPU, ~1 h)
    python -m artifacts.experiments.20261217_learned_place_read.dream roll canonical|learned
    python -m artifacts.experiments.20261217_learned_place_read.dream score

canonical: Codex's existing starts (built with the canonical read), linked. learned: starts rebuilt from reset with
the learned read (so earlier retrievals shape later writes, as they would in life). Scored: terrain agreement of the
dreamed view with the recorded view at each of 63 cells (dream_stats.py's ground), overall and by place category at
the real timeline (saccade.eval.ap1_metrics.panels): archived, archived after a witnessed change, recent, unseen.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import model as M

from . import readscore as R

A = "artifacts.experiments.20261216_aw1_readouts"
HERE = Path(__file__).resolve().parent
_init = M.PlaceMemory.__init__


def setup(cond):
    K = importlib.import_module(A + ".common")                    # K.C: the integration harness (Data, make, prior, R)
    C = K.C
    out = HERE / "run" / f"dream_{cond}"
    out.mkdir(parents=True, exist_ok=True)
    if cond == "learned":
        coef = torch.load(HERE / "run/coef.pt")["coef"].float()

        def init(self, cfg):
            _init(self, cfg)
            self.register_buffer("retrieval", coef.clone(), persistent=False)

        M.PlaceMemory.__init__ = init
        M.PlaceMemory.route, M.PlaceMemory.chunk, M.PlaceStream.read = R.route, R.chunk, R.stream_read
    else:
        for f in sorted(K.OUT.glob("prefix*.pt")):
            if not (out / f.name).exists():
                (out / f.name).symlink_to(f)
    return C, out


def starts(cond):
    C, out = setup(cond)
    S = importlib.import_module(A + ".starts")
    S.OUT = out
    S.run(False)


@torch.no_grad()
def roll(cond):
    C, out = setup(cond)
    S = importlib.import_module(A + ".starts")
    F = importlib.import_module(A + ".fit")
    Dr = importlib.import_module(A + ".dreams")
    RR = importlib.import_module(A + ".common").R
    d = C.Data()
    m, cfg, c = C.make()
    E = C.eye(m, c, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    old = C.prior()
    code = torch.load(F.location("motion", "perception", F.SEEDS[0]), map_location="cpu", weights_only=True)["code"]
    h = Dr.Driver(code)
    order = old.index(code)
    table = S.roots(d)
    for s in range(48):
        name = out / f"roll{s:03d}.npz"
        if name.exists():
            continue
        st, take = S.restore(m, out / f"prefix{s:03d}.pt")
        specs = table[take]
        batch = d.gather([(int(e), int(t - 1)) for e, t in specs], 16)
        batch["first"][:, 0] = False
        assert torch.equal(batch["position"][:, :1], st.pos)
        rows = []
        for step in range(15):
            k = step + 1
            seed = 6081210 + 400 * s + 10 * step                          # roll.py's seed per step
            h.lp = old(st.p, st.v, batch["prev_action"][:, k])[:, order]
            o = RR.advance(m, E, h, st, batch, k, seed, "sensed", st.p, st.v)
            rows.append({f: o[f] for f in ("p", "v", "step", "death", "rew", "mean")})
        res = {f: torch.stack([r[f] for r in rows], 1).float().numpy() for f in rows[0]}
        np.savez(name, take=take, ep=specs[:, 0], origin=specs[:, 1] - 1, **res)
        print(cond, s, flush=True)


def score():
    C = importlib.import_module(A + ".common").C
    S = importlib.import_module(A + ".starts")
    data = C.Data()
    table = S.roots(data)
    decoder = C.S.load_reader(C.W / "s1/results.reader.pt", C.W / "ckpt_10.pt", "cpu")
    L = data.l
    z = {}
    for cond in ("canonical", "learned"):
        parts = [dict(np.load(HERE / "run" / f"dream_{cond}" / f"roll{s:03d}.npz")) for s in range(48)]
        z[cond] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.testing.assert_array_equal(z["canonical"]["ep"], z["learned"]["ep"])
    np.testing.assert_array_equal(z["canonical"]["step"], z["learned"]["step"])
    ep, origin = z["canonical"]["ep"], z["canonical"]["origin"]
    N = len(ep)
    ix = data.starts[ep, None] + origin[:, None] + np.arange(1, 16)
    actual = L["s_view"][ix].reshape(N, 15, 63)
    alive = {c: np.cumsum(z[c]["death"], 1) - z[c]["death"] == 0 for c in z}
    ok = alive["canonical"] & alive["learned"]
    terr = {}
    for cond in z:
        p, v = torch.as_tensor(z[cond]["p"]).float(), torch.as_tensor(z[cond]["v"]).float()
        kind = [decoder(torch.cat([u[:, :63], w[:, None].expand(-1, 63, -1)], 2))["terr"].argmax(-1)
                for u, w in zip(p.flatten(0, 1).split(256), v.flatten(0, 1).split(256))]
        terr[cond] = torch.cat(kind).view(N, 15, 63).numpy()
    Q = C.Q
    eps = np.repeat(ep, 15)
    ts = (origin[:, None] + np.arange(1, 16)).reshape(-1)
    y, panels = Q.panels(L, eps, ts)
    res = {"roots": int(N), "steps_alive_both": int(ok.sum())}
    rng = np.random.default_rng(0)
    for name in ("clear", "archive", "archive_after_seen_change", "recent", "unseen", "changed"):
        mask = panels[name].reshape(N, 15, 63) & ok[..., None]
        if not mask.any():
            continue
        a = (terr["canonical"] == actual)[mask].astype(float)
        b = (terr["learned"] == actual)[mask].astype(float)
        g = np.broadcast_to(ep[:, None, None], mask.shape)[mask]
        u, inv = np.unique(g, return_inverse=True)
        dsum = np.bincount(inv, b - a, minlength=len(u))
        cnt = np.bincount(inv, minlength=len(u))
        boot = [dsum[t].sum() / cnt[t].sum() for t in rng.integers(len(u), size=(4000, len(u)))]
        res[name] = {"cells": int(mask.sum()), "games": len(u), "canonical": a.mean(), "learned": b.mean(),
                     "difference": float((b - a).mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}
    (HERE / "run/dream.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    {"starts": lambda: starts(sys.argv[2]), "roll": lambda: roll(sys.argv[2]), "score": score}[sys.argv[1]]()
