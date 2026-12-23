"""What each checkpoint's memory is worth in its own forecasts, and what it cost (PLAN.md, 5). The 144 DEV worlds and the late steps of
20261223_mamba_write_depth; uniform looks, real history, the model's own heads.
Three questions, kept apart (Codex, 20261223_writer_review): does far credit beat near, is the agent better than AP1.5 at no cost, and does the gain come through the memory:
is its own world's past worth more than another world's? (An empty memory is something the model never meets late in a world, so "off" flatters any memory.)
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
from saccade.predictive_eye import TRACE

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
        rows, worlds = [], D.worlds(dev)
        donor = E.tables(model, E.encode(model, cfg, [dev[i] for i in worlds[-1]]))[0]
        for ids in worlds:
            w = E.encode(model, cfg, [dev[i] for i in ids])
            c, (every, life) = w["c"], E.tables(model, w)
            other, donor = donor[:, torch.arange(every.shape[1]).clamp(max=donor.shape[1] - 1)], every     # the world before it, at the same step
            keep = ~c["first"][0].cpu()
            f = {a: E.forecast(model, E.believe(model, w, t), c) for a, t in (("on", None), ("off", torch.zeros_like(every)), ("this life only", life), ("another world's", other))}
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
    out["g1"], out["run"] = np.array([v["g1"] for v in mon["corpora"].values()]), np.array(ck.get("run", "AP1.5"))
    np.savez(OUT / f"read-{name}.npz", **out)
    print(name, "g1", dict(zip(mon["corpora"], out["g1"])), "next reward, late:", float(out["persistent reward, on"][:, LATE].mean()), flush=True)


def report():
    z = {k: dict(np.load(OUT / f"read-{k}.npz")) for k in ("start", "near", "far")}
    for k, v in z.items():                                               # the same worlds and games, whole and finite, from the runs they claim
        assert all(np.isfinite(q).all() for n, q in v.items() if n != "run"), f"{k}: a measurement is not finite"
        assert all(np.array_equal(v[n], z["start"][n]) for n in ("persistent reward", "persistent life")) and np.array_equal(v["ordinary"][:, 2], z["start"]["ordinary"][:, 2]), f"{k}: other worlds or games"
        assert k == "start" or str(v["run"]) == json.loads((OUT / k / "run.json").read_text())["id"], f"{k}: not this run's checkpoint"
    late = lambda k, q: z[k][f"persistent {q}"][:, LATE].astype(float)
    reward, life = late("start", "reward"), z["start"]["persistent life"]
    kinds = {"all": np.ones_like(reward, bool), "after a death": life[:, LATE] > life[:, 1259, None], "hits": reward < 0, "healing alone": np.isclose(reward, 0.1), "nothing": reward == 0}
    draw = np.random.default_rng(0).integers(len(reward), size=(4000, len(reward)))

    def diff(a, b, m=kinds["all"]):
        s, n = np.where(m, a - b, 0).sum(1), m.sum(1)
        return [float(s.sum() / n.sum()), *np.percentile(s[draw].sum(1) / n[draw].sum(1), [2.5, 97.5]).tolist()]
    gives = lambda k, without: late(k, f"reward, {without}") - late(k, "reward, on")
    pairs = {"far against near": ("near", "far"), "near against AP1.5": ("start", "near"), "far against AP1.5": ("start", "far")}
    out = {"loss": {k: float(late(k, "reward, on").mean()) for k in z},
           "next reward, loss saved": {n: {m: diff(late(a, "reward, on"), late(b, "reward, on"), q) for m, q in kinds.items()} for n, (a, b) in pairs.items()},
           "what the memory gives": {k: {"against another world's": diff(gives(k, "another world's"), 0), "against this life only": diff(gives(k, "this life only"), 0), "against none": diff(gives(k, "off"), 0)} for k in z},
           "more of it than": {n: diff(gives(b, "another world's"), gives(a, "another world's")) for n, (a, b) in pairs.items()}, "cost, relative": {}}
    for n, (a, b) in pairs.items():
        ratio = lambda q: float(q(b) / q(a) - 1)
        out["cost, relative"][n] = {"picture, ordinary": ratio(lambda k: z[k]["g1"][0]), "picture, persistent": ratio(lambda k: z[k]["g1"][1]), "next reward, ordinary": ratio(lambda k: z[k]["ordinary"][:, 0].sum()),
                                    "ending, ordinary": ratio(lambda k: z[k]["ordinary"][:, 1].sum()), "ending, persistent": ratio(lambda k: late(k, "continuation, on").mean())}
    looks = [np.fromfile(OUT / k / "predictive_gaze.bin", dtype=TRACE)["window"] for k in ("near", "far")]
    out["looks that differ between the arms"] = float((looks[0] != looks[1]).mean())
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda v: f"{1000 * v[0]:+.2f} [{1000 * v[1]:+.2f}, {1000 * v[2]:+.2f}]"
    print("late next-reward loss", {k: round(v, 5) for k, v in out["loss"].items()}, "; below, thousandths of a nat per step")
    for title in ("next reward, loss saved", "what the memory gives"):
        for k, v in out[title].items():
            print(f"{title}: {k:20s}" + "   ".join(f"{m} {f(q)}" for m, q in v.items()))
    for k, v in out["more of it than"].items():
        print(f"the memory gives more: {k:20s} {f(v)}")
    for k, v in out["cost, relative"].items():
        print(f"cost: {k:20s}" + "   ".join(f"{m} {q:+.2%}" for m, q in v.items()))
    print(f"looks that differ between the arms: {out['looks that differ between the arms']:.0%}")
    say = lambda v: "yes" if v[1] > 0 else "no, worse" if v[2] < 0 else "unresolved"
    harm = lambda n: ", ".join(f"{m} {q:+.1%}" for m, q in out["cost, relative"][n].items() if q > R["harm"]) or "none"
    print("1. does far credit beat near?", say(out["next reward, loss saved"]["far against near"]["all"]), "| cost over 1%:", harm("far against near"))
    print("2. is the agent better than AP1.5?", say(out["next reward, loss saved"]["far against AP1.5"]["all"]), "| cost over 1%:", harm("far against AP1.5"))
    print("3. through its memory? its own past beats another world's:", say(out["what the memory gives"]["far"]["against another world's"]), "| more than near's:", say(out["more of it than"]["far against near"]))


if __name__ == "__main__":
    measure(*sys.argv[2:4]) if sys.argv[1] == "measure" else report()
