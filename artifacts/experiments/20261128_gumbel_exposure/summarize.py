"""Paired episode bootstrap of the fixed-pool and unassisted results."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
OLD = ROOT.parent / "20261127_cache_free/run"


def paired(episode, before, after, ratio):
    _, ix = np.unique(episode, return_inverse=True)
    draws = np.random.default_rng(102933).integers(int(ix.max()) + 1, size=(10000, int(ix.max()) + 1))
    b, a = [np.bincount(ix, weights=values) for values in (before, after)]
    reduce = lambda x: x[draws].sum(1)
    if ratio:
        point, boot = 100 * (a - b).sum() / b.sum(), 100 * reduce(a - b) / reduce(b).clip(1e-15)
    else:
        point, boot = float((a - b).sum()), reduce(a - b)
    return [round(float(x), 5) for x in (point, *np.quantile(boot, (.025, .975)))]


def exposed(name, step, split):
    read = lambda u: torch.load(RUN / f"{name}_{split}_{u}.pt", weights_only=True, map_location="cpu")
    initial, trained = read(0), read(step)
    for key in ("ep", "time", "level", "offers"):
        assert np.array_equal(initial[key], trained[key]), key
    out = {"episodes": len(initial["ep"].unique()), "requests": len(trained["ep"]),
           "offers": int(initial["offers"].sum())}
    for how, row in (("initial", initial), ("trained", trained)):
        out[how] = {"retained": int(row["retained"].sum()), "mean_rank": float(row["rank_sum"].sum() / row["offers"].sum())}
    for k in ("full", "archive"):
        out[k + "_delta_pct_ci95"] = paired(initial["ep"], initial[k], trained[k], ratio=True)
    return out


def unassisted(name):
    path = RUN / f"{name}_unassisted.npz"
    if not path.exists():
        return None
    raw = np.load(OLD / "gp_model_1000_learned.npz")
    trained = np.load(path)
    valid = np.load(OLD / "gran_slice_diag.npz")["poolable"].astype(bool)
    for key in ("ep", "time", "count_archived_return"):
        np.testing.assert_array_equal(raw[key], trained[key], err_msg=key)
    return {k: paired(raw["ep"][valid], raw[f"intact/{k}"][valid], trained[f"intact/{k}"][valid], ratio=True)
            for k in ("archived_return", "full", "s0_archived_return", "s0_full", "lighting", "previous_moved", "new")}


def matched_exposure(step):
    exposed = f"g1_281132_u{step}"
    avoided = f"g1_control_281132_u{step}"
    a_path, b_path = [RUN / f"{name}_dev_{step}.pt" for name in (exposed, avoided)]
    if not (a_path.exists() and b_path.exists()):
        return None
    a, b = [torch.load(p, weights_only=True, map_location="cpu") for p in (a_path, b_path)]
    for key in ("ep", "time", "level", "offers"):
        assert torch.equal(a[key], b[key]), key
    m = {"exposure_vs_control_dev": {k: paired(a["ep"], b[k], a[k], True) for k in ("archive", "full")},
         "kept_count_difference_ci95": paired(a["ep"], b["retained"], a["retained"], False)}
    select = np.load(OLD / "gran_slice_diag.npz")["poolable"].astype(bool)
    paths = [RUN / f"{name}_unassisted.npz" for name in (exposed, avoided)]
    if all(p.exists() for p in paths):
        a, b = map(np.load, paths)
        for key in ("ep", "time", "count_archived_return"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        m["exposure_vs_control_unassisted"] = {
            k: paired(a["ep"][select], b[f"intact/{k}"][select], a[f"intact/{k}"][select], True)
            for k in ("archived_return", "full", "s0_archived_return", "s0_full")
        }
    return m


def archive_coverage(names):
    paths = [RUN / f"{name}_unassisted_picks.json" for name in ("base", *names)]
    if not all(p.exists() for p in paths):
        return None
    rows = {}
    for name, path in zip(("base", *names), paths):
        raw = json.loads(path.read_text())
        rows[name] = {"opportunities": raw["groups_needing"], "served": raw["groups_needing_served"]}
    assert len({v["opportunities"] for v in rows.values()}) == 1
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=192)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    out = {}
    for name in args.names:
        out[name] = {k: exposed(name, args.step, k) for k in ("train", "dev")}
        out[name]["unassisted"] = unassisted(name)
    matched = matched_exposure(args.step)
    if matched is not None:
        out["paired_exposure_effect"] = matched
    coverage = archive_coverage(args.names) if args.step == 768 else None
    if coverage is not None:
        out["archive_group_coverage"] = coverage
    path = RUN / f"summary_{args.step}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
