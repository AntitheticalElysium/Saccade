"""Diagnostic only. Reuse the frozen evidence labels and classifier with alternative 256-wide representations."""

from pathlib import Path
import json, sys, time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / "20261219_belief_audit"))
import payload as old


def read(g, state, held):
    z = old.assemble(g, state, held)
    x = dict(np.load(old.DATA / f"meta{g}.npz"))
    a = z["w"] % 24
    s = z["src"]
    ix = (a[:, None], s[:, None] + np.arange(2))

    def fetch(k):
        return torch.tensor(np.load(old.DATA / f"{g}_{k}.npy", mmap_mode="r")[ix])

    fix = fetch("fix").long()
    win = (fix[..., 0] - 1) * 7 + fix[..., 1] - 1
    obs = torch.cat(
        [fetch("p").flatten(2), fetch("g").flatten(2), F.one_hot(win, 49).float(), fetch("v").float()], -1
    )
    act = F.one_hot(torch.tensor(x["act"][a, s]).long(), 17)
    r = torch.tensor(x["reward"][a, s + 1])
    value = (
        torch.cat(
            [
                obs.flatten(1),
                act,
                r.sign()[:, None] * torch.log1p(r.abs())[:, None],
                torch.tensor(x["done"][a, s + 1])[:, None],
            ],
            1,
        )
        .bfloat16()
        .float()
    )
    rec = (
        F.linear(value, state["read.v.weight"].bfloat16().float(), state["read.v.bias"].bfloat16().float())
        .bfloat16()
        .float()
    )
    assert np.array_equal(rec.numpy(), z["value"])
    z["raw"] = value.numpy()
    return z


def project(x, seed):
    rng = torch.Generator().manual_seed(seed)
    mat = torch.randn(256, x.shape[1], generator=rng)
    return (torch.from_numpy(x) @ (mat.T / x.shape[1] ** 0.5)).bfloat16().float().numpy()


def run():
    torch.set_num_threads(2)
    tic = time.monotonic()
    st = torch.load(old.SRC / "run/final_1800.pt", mmap=True, map_location="cpu", weights_only=False)["belief"]
    data = [read(g, st, g >= 9) for g in range(13) if g != 4]
    allrec = {k: np.concatenate([a[k] for a in data]) for k in data[0]}
    del data
    held = allrec["w"] >= 216
    typ = allrec["tag"] == "drink"
    truth = allrec["truth"]
    prev = np.load(P / "20261219_belief_audit/payload.npz")
    for j in ["w", "src", "truth", "tag"]:
        assert np.array_equal(allrec[j][held], prev[j])
    result = {}
    raw = allrec["raw"]
    course = allrec["coarse"]
    visual = raw[:, :3858].reshape(len(raw), 2, -1)
    delta = visual[:, 1] - visual[:, 0]
    _, idx = np.unique(np.c_[allrec["w"][held], allrec["src"][held]], return_index=True, axis=0)
    print("records", len(raw), held.sum(), len(idx), flush=True)

    def decode(x):
        y = np.empty((held.sum(), 3, 2), int)
        for flag in [True, False]:
            tr = (typ == flag) & ~held
            use = (typ == flag) & held
            y[typ[held] == flag] = old.classify(x[tr], x[use], truth[tr])
        return y

    preds = {}
    for name in [
        "value",
        "output",
        "recent",
        "coarse",
        "slot",
        "whole",
        "p_only",
        "change",
        "p_change",
        "split",
    ]:
        if name in allrec:
            y = prev[name][None]
            if name == "value":
                y0 = decode(allrec["value"])
                print("V agreement", float((y0 == y[0]).mean()), flush=True)
                assert (y0 == y[0]).mean() > 0.99
        else:
            pred = []
            for seed in [1826, 1827]:
                if name == "split":
                    a = project(visual[:, 0], seed)[:, :128]
                    b = project(delta, seed + 26)[:, :128]
                    xx = np.concatenate([a, b], 1)
                else:
                    xx = project(
                        dict(whole=raw, p_only=course, change=delta, p_change=delta[:, :1296])[name], seed
                    )
                pred.append(decode(xx))
            y = np.stack(pred)
        preds[name] = y
        acc = np.diff(y, axis=-1)[..., 0] == np.diff(truth[held], axis=1)[None]
        raw_rate = acc.mean(1)
        hit = acc[:, :, 1:].mean((0, 2))
        boot = old.Boot(allrec["w"][held])
        result[name] = dict(
            mlp=boot.estimate(hit),
            unique=float(hit[idx].mean()),
            per=raw_rate.tolist(),
            by_event={t: float(hit[allrec["tag"][held] == t].mean()) for t in np.unique(allrec["tag"])},
        )
        print(
            name,
            round(float(hit.mean()), 4),
            np.round(raw_rate, 3),
            round(time.monotonic() - tic, 1),
            flush=True,
        )
    np.savez_compressed(ROOT / "payloads.npz", **preds, **{j: prev[j] for j in ["w", "src", "truth", "tag"]})
    (ROOT / "payloads.json").write_text(json.dumps(result, indent=1, default=lambda v: v.tolist()) + "\n")


if __name__ == "__main__":
    run()
