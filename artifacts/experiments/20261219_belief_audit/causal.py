"""Fully replay the most diagnostic 752 world calls on alternate, prefix-respecting beliefs."""

import time
import torch
import numpy as np
import sys
from archive import ROOT, RUN, Boot, decode, digit, save
from beliefs import E, R, DEV, T, load, ARMS

S = E.S
CONDITIONS = ["on", "prior_off", "rotate", "newest"]


@torch.no_grad()
def run(m, h, w):
    x = R.device(R.data(w))
    x.model = m
    bp = torch.tensor(np.load(RUN / f"bp{w}.npy"), device=DEV)
    old = dict(np.load(E.OUT / f"test_{w}.npz"))
    actual = old["c_counter"][:, :, list(old["c_arms"]).index("world_on")]
    fields = []
    refs = []
    for i, t in enumerate(old["c_t"] + 1):
        slot = old["c_slot"][i]
        f = R.memory(x, [int(t)])
        draws = 4
        width = max(1, min(draws, 300000 // max(len(f.evt), 1)))
        noise = S.randoms([t], x.world, draws)
        choices = []
        for name in CONDITIONS:
            x.bp = bp[ARMS.index(name)]
            c = R.context(m, x, f.t, True, 1120000 + w * 50)
            pred = []
            for lo in range(0, draws, width):
                n = min(width, draws - lo)
                g = S.expand(f, n)
                eps = tuple(z[lo : lo + n] for z in noise)
                with T.autocast(DEV, m.cfg):
                    h.inputs(g)
                    p, v = R.predict(m, S.multiply(c, n), g, h, eps, None, 4)
                pred.append(p[:, slot])
            choices.append(torch.cat(pred))
        fields.append(torch.stack(choices))
        refs.append(actual[:, i, slot - 64])
    src = torch.stack(fields).cpu().numpy()
    delta = abs(src[:, 0] - np.stack(refs))
    return dict(w=np.full(len(fields), w), t=old["c_t"], slot=old["c_slot"], pred=src, diff=delta.max((1, 2)))


def summary():
    data = dict(np.load(ROOT / "causal.npz"))
    ref = dict(np.load(ROOT / "counters.npz"))
    assert np.array_equal(data["t"], ref["t"]) and np.array_equal(data["w"], ref["world"])
    guess = digit(decode(), data["slot"], data["pred"])
    test = ref["after"] != ref["native"]
    result = dict(
        max_diff=data["diff"].max(),
        any_diff=(data["diff"] > 0).sum(),
        archived_changes=(guess[:, 0] != ref["guess"][:, 0]).sum(),
    )
    for tag, sel in [("all", test | ~test), ("conflict", test), ("aligned", ~test)]:
        b = Boot(data["w"][sel])
        hit = guess[sel] == ref["after"][sel, None, None]
        res = result[tag] = {}
        for i, name in enumerate(CONDITIONS):
            res[name] = dict(
                correct=hit[:, i].sum(),
                n=hit[:, i].size,
                mean=hit[:, i].mean(),
                delta=b.estimate(hit[:, i].mean(1) - hit[:, 0].mean(1)),
                different=(guess[sel, i] != guess[sel, 0]).sum(),
            )
        print(tag, {k: (v["correct"], v["different"]) for k, v in res.items()})
    save("causal", result)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        m, h, *_ = load()
        tic = time.monotonic()
        results = []
        for w in np.unique(np.load(ROOT / "counters.npz")["world"]):
            path = RUN / f"causal{w}.npz"
            if not path.exists():
                p = run(m, h, int(w))
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **p)
                tmp.replace(path)
            results.append(dict(np.load(path)))
            print(
                w,
                len(results[-1]["t"]),
                results[-1]["diff"].max(),
                round(time.monotonic() - tic, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        np.savez_compressed(
            ROOT / "causal.npz", **{k: np.concatenate([q[k] for q in results]) for k in results[0]}
        )
    summary()
