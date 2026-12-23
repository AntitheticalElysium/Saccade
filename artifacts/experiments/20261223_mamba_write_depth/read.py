"""Reads the fits: each source and writer against no past, and the planned contrasts, resampling the 144 test worlds. -> results.json"""
import json

import numpy as np

from pathlib import Path

OUT = Path.home() / ".cache/saccade_runs/20261223_mamba_write_depth"
T = np.load(OUT / "targets.npz")
after, y = T["after"], T["y"]
kinds = {"all": np.ones_like(after), "after a death": after, "hits (negative rewards)": y < 9, "healing alone (+0.1)": y == 10, "no reward": y == 9}
load = lambda s, w: np.mean([np.load(p)["dev"] for p in sorted(OUT.glob(f"fit-{s}-{w}-*.npz"))], 0)
draw = np.random.default_rng(0).integers(144, size=(4000, 144))


def gain(a, b, m=kinds["all"]):
    d, c = np.where(m, a - b, 0).reshape(144, -1).sum(1), m.reshape(144, -1).sum(1)
    return [float(d.sum() / c.sum()), *np.percentile(d[draw].sum(1) / c[draw].sum(1), [2.5, 97.5]).tolist()]


none, arms, out = load("none", "none"), {}, {"no past": float(load("none", "none").mean()), "the checkpoint alone": float(T["base"].mean()), "saved against no past": {}, "contrasts": {}}
for s in ("post3", "post6", "cmd3", "cmd6", "quiet post6", "quiet cmd6"):
    for w in ("own", "plain", "random", "diluted", "recent", "trained"):
        if list(OUT.glob(f"fit-{s}-{w}-*.npz")):
            arms[s, w] = load(s, w)
            f = sorted(OUT.glob(f"fit-{s}-{w}-*.npz"))
            out["saved against no past"][f"{s} {w}"] = {"loss": float(arms[s, w].mean()), "per fit": [round(float(np.load(q)["dev"].mean()), 5) for q in f], "rate": float(np.load(f[0])["rate"]),
                                                        "another world's past": float(np.mean([np.load(q)["shuffled"].mean() for q in f])), **{k: gain(none, arms[s, w], m) for k, m in kinds.items()}}
for name, a, b in (("six layers against three, after the result, trained writers", ("post3", "trained"), ("post6", "trained")), ("the same, no trained writer (plain)", ("post3", "plain"), ("post6", "plain")),
                   ("the command after six against the result after three, trained", ("post3", "trained"), ("cmd6", "trained")), ("the same, plain", ("post3", "plain"), ("cmd6", "plain")),
                   ("six against three with the read switched off, trained writers", ("post3", "trained"), ("quiet post6", "trained")), ("the same, read off, no trained writer (plain)", ("post3", "plain"), ("quiet post6", "plain")),
                   ("what the read adds to the state after six, trained writers", ("quiet post6", "trained"), ("post6", "trained")), ("what the read adds to it, plain", ("quiet post6", "plain"), ("post6", "plain")),
                   ("training the writer, at three", ("post3", "plain"), ("post3", "trained")), ("training the writer, at six (command)", ("cmd6", "plain"), ("cmd6", "trained")),
                   ("credit over the whole past against the last 64, at three", ("post3", "recent"), ("post3", "trained")), ("the same, at six (command)", ("cmd6", "recent"), ("cmd6", "trained")),
                   ("full-size credit against its diluted share, last 64, at three", ("post3", "diluted"), ("post3", "recent")), ("AP1.5's own writer against a random one", ("post3", "random"), ("post3", "own")),
                   ("a plain memory of the command after six against AP1.5's own writer", ("post3", "own"), ("cmd6", "plain"))):
    if a in arms and b in arms:
        out["contrasts"][name] = gain(arms[a], arms[b])
if list(OUT.glob("q9[0-4].npz")):                                      # what AP1.5's memory already gives its own forecast: the read off, against on
    lp = np.concatenate([np.load(OUT / f"q{g}.npz")["quiet lp"][:, 1265:1265 + 19 * 64] for g in range(89, 95)]).astype(np.float64)
    lp = np.concatenate([lp, np.log((1 - np.exp(lp).sum(-1, keepdims=True)).clip(1e-15))], -1).reshape(*y.shape, -1)
    out["contrasts"]["AP1.5's own read, in its own forecast (off against on)"] = gain(-np.take_along_axis(lp, y[..., None], -1)[..., 0], T["base"])
json.dump(out, open(Path(__file__).with_name("results.json"), "w"), indent=1)
f = lambda v: f"{1000 * v[0]:+6.2f} [{1000 * v[1]:+.2f}, {1000 * v[2]:+.2f}]"
print(f"no past {out['no past']:.5f}; the checkpoint alone {out['the checkpoint alone']:.5f}. Saved against no past, thousandths of a nat per step:")
for k, v in out["saved against no past"].items():
    print(f"  {k:16s} loss {v['loss']:.5f}  rate {v['rate']:<7g} all {f(v['all'])}   after a death {f(v['after a death'])}   hits {1000 * v['hits (negative rewards)'][0]:+6.0f}   healing {1000 * v['healing alone (+0.1)'][0]:+6.0f}   nothing {1000 * v['no reward'][0]:+5.2f}")
for k, v in out["contrasts"].items():
    print(f"  {k:72s} {f(v)}")
