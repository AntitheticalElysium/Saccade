"""Offline accounting only. Reuse all three already-trained readers in the old local diagnostic."""

from pathlib import Path
import json
from importlib import import_module
import torch
import numpy as np
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "20261217_active_recollection" / "run"
U = import_module("artifacts.experiments.20261217_active_recollection.update")


def compare(ep, values, ref):
    _, ids = np.unique(ep, return_inverse=True)
    ids = ids.ravel()
    total = np.bincount(ids)
    delta = np.bincount(ids, weights=values.astype(float) - ref.astype(float))
    draws = np.random.default_rng(121819).integers(len(total), size=(4000, len(total)))
    ratios = delta[draws].sum(1) / total[draws].sum(1)
    return dict(
        mean=values.mean(),
        diff=delta.sum() / len(ids),
        lo=np.quantile(ratios, 0.025),
        hi=np.quantile(ratios, 0.975),
        rescue=(values & ~ref).sum(),
        lost=(~values & ref).sum(),
    )


def as_attention(scores, v):
    # At the oldest valid item alpha = 1. All remaining alphas are sigmoid(score).
    # Log weight at i = log(alpha_i) + sum_{j>i} log(1-alpha_j).
    first = v & (v.int().cumsum(1) == 1)
    s = scores.double()
    future = (F.logsigmoid(-s) * v).flip(1).cumsum(1).flip(1)
    exclusive = F.pad(future[:, 1:], (0, 1))
    logits = F.logsigmoid(s).masked_fill(first, 0.0) + exclusive
    return logits.masked_fill(~v, -torch.inf).softmax(1)


@torch.no_grad()
def main():
    w = dict(np.load(SRC / "witness.npz"))
    u = dict(np.load(SRC / "updated.npz"))
    np.testing.assert_array_equal(w["ep"], u["ep"])
    paths = sorted(SRC.glob("rel_dev_????.npz"))
    d = {
        k: torch.as_tensor(np.concatenate([np.load(p)[k] for p in paths]))
        for k in ("evidence", "valid", "value", "ep")
    }
    np.testing.assert_array_equal(d["ep"].numpy(), u["ep"])
    d["evidence"][~d["valid"]] = 0
    probe = torch.nn.Sequential(torch.nn.Linear(24, 96), torch.nn.SiLU(), torch.nn.Linear(96, 17))
    probe.load_state_dict(torch.load(SRC / "rel_probe.pt", weights_only=True))
    table = {k: w[k + "_correct"].astype(bool) for k in ["age", "latest", "content", "all", "average"]}
    table.update({k: u[k + "_correct"].astype(bool) for k in ["constant", "gaze"]})
    info = {k: w[k + "_mass"] for k in ["latest", "age", "content", "all"]}
    en = []
    labels = {}
    maxerr = 0.0
    for mode in ["constant", "content"]:
        preds = []
        for seed in U.SEEDS:
            net = U.Update(mode)
            net.load_state_dict(torch.load(SRC / f"update_{mode}_{seed}.pt", weights_only=True)["state"])
            groups = []
            for ix in torch.arange(len(d["value"])).split(512):
                x = d["evidence"][ix].float()
                v = d["valid"][ix]
                y = x.clone()
                y[:, :, 24] = 0
                if mode == "constant":
                    y.zero_()
                s = net.write(y).squeeze(-1)
                _, out, _, wt = net(d, ix, check=True)
                att = as_attention(s, v)
                maxerr = max(maxerr, (att - wt).abs().max().item())
                one = {
                    "natural": out,
                    "attention": (att[:, :, None] * x.double()).sum(1)[:, :24].float(),
                    "mass": wt[:, -1],
                    "two": wt[:, -2:].sum(1),
                    "four": wt[:, -4:].sum(1),
                }
                if mode == "content":
                    col = torch.arange(x.size(1))[None, :].expand(len(ix), -1)
                    start = x.size(1) - v.sum(1, keepdim=True)
                    order = torch.where(v & (col < x.size(1) - 1), x.size(1) - 2 + start - col, col)
                    rev = dict(valid=v, evidence=x.gather(1, order[..., None].expand_as(x)))
                    assert torch.equal(rev["evidence"][:, -1], x[:, -1])
                    one["reverse"] = net(rev, torch.arange(len(ix)))[1]
                    for n in [2, 4]:
                        short = dict(evidence=x[:, -n:], valid=v[:, -n:])
                        one["keep" + str(n)] = net(short, torch.arange(len(ix)))[1]
                groups.append(one)
            preds.append({k: torch.cat([z[k] for z in groups]) for k in groups[0]})
        av = {k: torch.stack([p[k] for p in preds]).mean(0) for k in preds[0]}

        def correct(a):
            return (probe(a).argmax(1) == d["value"]).numpy()

        k = "ordered" if mode == "content" else mode
        table[k] = correct(av["natural"])
        np.testing.assert_array_equal(table[k], u[mode + "_correct"])
        table[k + "_softmax"] = correct(av["attention"])
        for field in ("natural", "attention"):
            labels[k + "_" + field] = probe(av[field]).argmax(1).numpy().astype(np.int8)
        for t in ["mass", "two", "four"]:
            info[k + "_" + t] = av[t].numpy()
        if mode == "content":
            for h in ["reverse", "keep2", "keep4"]:
                table[h] = correct(av[h])
            en = [correct(p["natural"]) for p in preds]
    assert maxerr < 2e-6
    output = dict(
        n=len(u["ep"]), max_error=maxerr, miscompared=int((table["ordered_softmax"] != table["ordered"]).sum())
    )
    rows = {}
    for mask in ["shared", "witnessed", "occlusion", "stable", "clear", "long"]:
        sel = w[mask].astype(bool)
        ep = u["ep"][sel]
        rows[mask] = dict(
            n=int(sel.sum()),
            episodes=len(np.unique(ep)),
            history_median=float(np.median(d["valid"].sum(1).numpy()[sel])),
            fits=[z[sel].mean() for z in en],
            accuracy={k: compare(ep, v[sel], table["ordered"][sel]) for k, v in table.items()},
            weights={k: float(v[sel].mean()) for k, v in info.items()},
        )
        print(mask, rows[mask]["n"], {k: round(v["mean"], 4) for k, v in rows[mask]["accuracy"].items()})
    output["results"] = rows
    output["different_labels"] = {
        k: int(np.sum(labels[k + "_natural"] != labels[k + "_attention"])) for k in ("ordered", "constant")
    }
    (ROOT / "results.json").write_text(json.dumps(output, default=lambda x: x.tolist(), indent=2) + "\n")
    np.savez_compressed(
        ROOT / "paired.npz",
        ep=u["ep"],
        **{m: w[m] for m in rows},
        **table,
        **labels,
        **{"weight_" + k: v for k, v in info.items()},
    )
    print("softmax peak error", maxerr, output["miscompared"])


if __name__ == "__main__":
    main()
