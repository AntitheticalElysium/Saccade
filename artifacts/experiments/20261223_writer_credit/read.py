"""What each checkpoint's memory is worth in its own forecasts, and what it cost (PLAN.md, 5). The 144 DEV worlds and the late steps of
20261223_mamba_write_depth; uniform looks, real history, the model's own heads.
    python read.py measure CHECKPOINT NAME      # from the repository root, GPU -> OUT/read-NAME.npz
    python read.py report                       # -> results.json and the rules' answers"""
import json, os, sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T
from saccade.eval import memory as E

HERE, OUT = Path(__file__).parent, Path.home() / ".cache/saccade_runs/20261223_writer_credit"
R = yaml.safe_load((HERE / "config.yaml").read_text())
LATE = slice(1265, 1265 + 19 * 64)


@torch.no_grad()
def measure(path, name):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg, model = ck["cfg"], M.M0(ck["cfg"]).to(E.DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    split, out = D.load_split(cfg), {}
    dev = [e for e in split["dev"] if e.store == E.STORE]
    single = [e for e in split["monitor"] if not e.world]
    with T.autocast(E.DEV, cfg):
        rows = []
        for ids in D.worlds(dev):
            w = E.encode(model, cfg, [dev[i] for i in ids])
            c, (every, life) = w["c"], E.tables(model, w)
            keep = ~c["first"][0].cpu()
            f = {a: E.forecast(model, E.believe(model, w, t), c) for a, t in (("on", None), ("off", torch.zeros_like(every)))}
            number = c["episode"][0].cpu()[keep].numpy()
            rows.append({"reward": c["reward"][0].cpu()[keep].numpy(), "life": number - number[0], **{f"{q}, {a}": f[a][q][keep].numpy() for a in f for q in ("reward", "continuation")}})
        out = {f"persistent {k}": np.stack([r[k][:2520] for r in rows]) for k in rows[0]}
        lost = []
        for e in single:
            w = E.encode(model, cfg, [e])
            f, keep = E.forecast(model, E.believe(model, w), w["c"]), ~w["c"]["first"][0].cpu()
            lost.append([float(f[q][keep].sum()) for q in ("reward", "continuation")] + [int(keep.sum())])
        out["ordinary"] = np.array(lost)
    mon = T.monitor(model, cfg, split["monitor"])
    out["g1"] = np.array([v["g1"] for v in mon["corpora"].values()])
    np.savez(OUT / f"read-{name}.npz", **out)
    print(name, "g1", dict(zip(mon["corpora"], out["g1"])), "next reward, late:", float(out["persistent reward, on"][:, LATE].mean()), flush=True)


def report():
    z = {k: np.load(OUT / f"read-{k}.npz") for k in ("start", "near", "far")}
    late = lambda k, q: z[k][f"persistent {q}"][:, LATE]
    reward, life = late("start", "reward"), z["start"]["persistent life"]
    kinds = {"all": np.ones_like(reward, bool), "after a death": life[:, LATE] > life[:, 1259, None], "hits": reward < 0, "healing alone": np.isclose(reward, 0.1), "nothing": reward == 0}
    draw = np.random.default_rng(0).integers(len(reward), size=(4000, len(reward)))

    def diff(a, b, m):
        s, n = np.where(m, a - b, 0).sum(1), m.sum(1)
        return [float(s.sum() / n.sum()), *np.percentile(s[draw].sum(1) / n[draw].sum(1), [2.5, 97.5]).tolist()]
    out = {"what the memory gives (off minus on)": {k: {m: diff(late(k, "reward, off"), late(k, "reward, on"), q) for m, q in kinds.items()} for k in z}}
    pairs = {"far credit against near": ("near", "far"), "near credit against AP1.5": ("start", "near"), "far credit against AP1.5": ("start", "far")}
    out["next reward, loss saved"] = {n: {m: diff(late(a, "reward, on"), late(b, "reward, on"), q) for m, q in kinds.items()} for n, (a, b) in pairs.items()}
    out["loss"] = {k: float(late(k, "reward, on").mean()) for k in z}
    out["cost, relative"] = {n: {"picture, ordinary": float(z[b]["g1"][0] / z[a]["g1"][0] - 1), "picture, persistent": float(z[b]["g1"][1] / z[a]["g1"][1] - 1),
                                 **{f"{q}, ordinary": float(z[b]["ordinary"][:, i].sum() / z[a]["ordinary"][:, i].sum() - 1) for i, q in enumerate(("next reward", "continuation"))}}
                             for n, (a, b) in pairs.items()}
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda v: f"{1000 * v[0]:+.2f} [{1000 * v[1]:+.2f}, {1000 * v[2]:+.2f}]"
    for title in ("what the memory gives (off minus on)", "next reward, loss saved"):
        print(title + ", thousandths of a nat per step")
        for k, v in out[title].items():
            print(f"  {k:28s}" + "   ".join(f"{m} {f(q)}" for m, q in v.items()))
    for k, v in out["cost, relative"].items():
        print(f"cost, {k:28s}" + "   ".join(f"{m} {q:+.2%}" for m, q in v.items()))
    gain, bar = out["next reward, loss saved"]["far credit against near"]["all"], R["harm"]
    harm = [m for m, q in out["cost, relative"]["far credit against near"].items() if q > bar]
    print("RULE:", "far credit costs elsewhere: " + ", ".join(harm) if harm else "far credit helps" if gain[1] > 0 else "far credit hurts" if gain[2] < 0 else "unresolved")


if __name__ == "__main__":
    measure(*sys.argv[2:4]) if sys.argv[1] == "measure" else report()
