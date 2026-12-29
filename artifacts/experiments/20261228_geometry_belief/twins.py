"""Counterfactual replay with the same actions, noise, illumination and geometry.
Only episodes with no recent visible or prompted cue enter the main comparison.
"""

import sys, time, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import native as N
from native import OUT, PICK, GROUPS
import inside
import decode as P
from survey import turn
from evidence import interval

HERE = Path(__file__).parent.resolve()
CASES = json.loads((HERE / "counterfactual.json").read_text())["cases"]
SRC = OUT / "material"
DEST = OUT / "twins"


@torch.no_grad()
def produce(groups):
    net, cfg, _ = N.network(2)
    hooked, nh, mh, reset, values, _ = inside.instrument(net)
    # The material was exchanged only in the renderer. Metric depths from the
    # factual walk stay genuine since colors have no effect on ray geometry.
    tic = time.monotonic()
    DEST.mkdir(exist_ok=True)
    for name, case in CASES.items():
        g, j = case["group"], case["slot"]
        if g not in groups:
            continue
        out = DEST / f"{name}.npz"
        if out.exists():
            continue
        assert (SRC / out.name).exists(), out.name
        i, k = case["i"], case["j"]
        v = N.record(g, j)
        test = np.load(SRC / out.name)
        proof = json.loads(str(test["stats"]))
        survey = np.load(OUT / f"survey{g}.npz")
        labels = survey["requested"][j]
        colours = survey["colours"][j]
        eligible = np.array(case["indices"])[proof["qualified"]]
        stats = {"proof": proof, "unchanged": len(eligible)}
        # Task-consistent older prompts refer to the same physical targets.
        new = colours.copy()
        new[[i, k]] = new[[k, i]]
        assert torch.equal(v["felt"][0, :, 3:], torch.from_numpy(colours[labels]))
        w = {z: a.clone() for z, a in v.items()}
        w["frames"][0, test["time"], :, :, :3] = torch.from_numpy(test["image"])
        w["felt"][0, :, 3:] = torch.from_numpy(new[labels])
        assert torch.equal(w["frames"][..., 3], v["frames"][..., 3])
        assert torch.equal(w["position"], v["position"]) and torch.equal(w["action"], v["action"])
        for u in PICK[eligible]:
            assert torch.equal(w["frames"][0, u - 64 : u + 1], v["frames"][0, u - 64 : u + 1])
            assert torch.equal(w["felt"][0, u - 64 : u + 1], v["felt"][0, u - 64 : u + 1])
        for u in PICK[np.array(case["indices"])[case["never"]]]:
            assert torch.equal(w["felt"][0, : u + 1], v["felt"][0, : u + 1])
        q, e, one, mini = N.project(net, w)
        b = net.belief
        reset()
        h = b.norms[-1].register_forward_pre_hook(nh)
        l = b.mixers[-1].register_forward_pre_hook(mh)
        with patch.object(N.M.FunctionalMamba3, "forward", hooked):
            a, store = N.recall(net, cfg, w, q, e)
        h.remove()
        l.remove()
        own = values()["sketch"]
        keep = {k: x[0, PICK].numpy() for k, x in a.items()}
        keep.update(
            sketch=own.numpy(),
            one=N.pack(net, w, one)[0, 2 * PICK].numpy(),
            input=N.pack(net, w, e)[0, 2 * PICK].numpy(),
            without=N.replay(net, w, e)[0, PICK].numpy(),
        )
        # Cues that cannot carry old evidence must not give the answer away.
        parent = np.load(OUT / "native2" / out.name)
        if len(eligible):
            assert np.array_equal(keep["one"][eligible], parent["one"][eligible])
        before = np.where(
            (PICK < test["time"][0]) & (PICK < np.flatnonzero(np.r_[np.isin(labels, [i, k]), True])[0])
        )[0]
        if len(before):
            assert abs(keep["belief"][before] - parent["belief"][before]).max() < 0.0001
        with out.with_suffix(".part").open("wb") as f:
            np.savez(f, **keep, review=json.dumps(stats))
        out.with_suffix(".part").replace(out)
        print(name, len(eligible), round(time.monotonic() - tic, 1), flush=True)
        if j % 6 == 5:
            N.D.shard.cache_clear()


if __name__ == "__main__":
    produce(list(map(int, sys.argv[1:])) if sys.argv[1:] else GROUPS["dev"])
