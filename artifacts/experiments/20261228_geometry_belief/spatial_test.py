"""Replicate the delayed relationship test with a matched learned error and covariance control."""

from collections import defaultdict
import sys, time, json
from unittest.mock import patch
import torch, numpy as np
import spatial_update as S
import resurvey as R
import transfer as X
from hidden import l2
from walk_data import E, ROOT, TIMES, RAY, turn, addresses
from spatial_update import H, CE, L, W
from resurvey import Z

FRESH = (134, 135)
MODES = ("old", *S.CASES)
SCHEDULE = TIMES[::8]


def load():
    return {
        (m, i): H.restore("persistent-linked", s)[0] if m == "old" else S.restore(m, s)[0]
        for i, s in enumerate(E.SEEDS)
        for m in MODES
    }


def prefix(model, label, input, lens, ix, check=False):
    basis, ids, signal, first, second = CE.params(model, input, lens, ix, SCHEDULE)
    key = (basis[0, ids] - basis[0, SCHEDULE][None, :, None]) / np.sqrt(2)
    h0 = basis.new_zeros(len(basis), 1, 2, S.D)
    if label == "old":
        # Equivalent to H.online with native activity and decay absent.
        h = h0[:, 0]
        path = []
        for t in range(key.shape[1]):
            d = key[:, t]
            y = signal[:, t] * first[:, t, :, None] - second[:, t, :, None] * (d @ h.mT)
            h = h + y.mT @ d
            path.append(h)
        stack = torch.stack(path, 1)
    else:
        stack = S.sequence(key, signal, first, second, model.carry)
    field = torch.cat([h0, stack], dim=1)
    if check:
        # Compare event-by-event operation to the actual training forward function.
        table = L.bank([10])
        v = L.sample(table, torch.arange(24), 0, 1, ix)
        assert torch.equal(ids[:, :108], v["old"])
        q = model.codes(v["cue"], v["question"])
        a = model(v)
        b = q @ field[:, 1:109].mT
        gap = (a - b).abs().max().item()
        # Real training stores the comparison statistics before or after fp16 rounding?
        print("training_gap", label, ix, gap, flush=True)
        assert gap < 0.004
    return basis[0].numpy(), field.numpy()


def closest_epoch(t):
    return np.searchsorted(SCHEDULE, t, side="left")


def score_rows(f, rec, data, raw, late):
    lane, q, r, cut = [rec[k] for k in ("j", "q", "s", late)]
    pose = data["pose"]
    old = pose[lane[:, None], r, :2]
    ref = raw["pose"][lane[:, None], r, :2]
    now = pose[lane, q]
    real = raw["pose"][lane, q]
    true = turn(now[:, None, 2] - real[:, None, 2], ref - real[:, None, :2])
    xyz = rec["archive"]
    targets = rec["distance"]

    def norm(a):
        return l2(a[:, 0] - a[:, 1])

    def grade(adjustment):
        v = old + adjustment
        return dict(
            object=abs(norm(xyz + adjustment) - targets),
            ray=abs(norm(xyz + adjustment) - rec["rays"]),
            camera=abs(norm(v) - norm(ref)),
            vector=norm(v - true),
            own=l2(v - now[:, None, :2] - true).mean(1),
        )

    out = {"file": grade(0.0)}
    for mode, (key, h) in f.items():

        def shift(field):
            return key[r] @ field.transpose(0, 2, 1) / np.sqrt(2.0)

        idx = closest_epoch(q)
        then = closest_epoch(cut)
        start = h[lane, then]
        end = h[lane, idx]
        donor = (lane + 2) % 24
        wrong = start + h[donor, idx] - h[donor, then]
        for tag, tensor in [("held", start), ("later", end), ("other", wrong)]:
            # Body-relative answers must change with the camera. Subtract the same
            # endpoint in all cases, which cancels when scoring distance.
            correction = shift(tensor) - (key[q][:, None, :] @ tensor.transpose(0, 2, 1)) / np.sqrt(2.0)
            out[f"{mode}-{tag}"] = grade(correction)
    return {m + "-" + k: y for m, vs in out.items() for k, y in vs.items()}


def surfaces(g, f, activity, raw, data):
    j, s, k, t, c = activity[activity[:, 0] == g, 1:].T
    pose = data["pose"]
    z = RAY[k] * raw["estimated"][j, s, k, None]
    xy = pose[j, s, :2] + turn(pose[j, s, 2], z[:, :2])
    hit = lambda u: addresses.project(np.c_[xy + u, z[:, 2]], pose[j, t], c).astype(float)
    rates = dict(file=hit(0.0), maze=g * 24 + j)
    for tag, (basis, state) in f.items():
        field = state[j, closest_epoch(t)]
        query = (basis[s] - basis[t]) / np.sqrt(2.0)
        rates[tag] = hit(np.einsum("bij,bj->bi", field, query))
    return rates


def read_results(listing, only=False):
    # Mean over the two independently fitted readers for this question, then by walk.
    merged = {k: np.concatenate([a[k] for a in listing], axis=1) for k in listing[0]}
    groups = merged["maze"][0]
    assert np.array_equal(groups, merged["maze"][1])
    if only:
        tab = {
            "samples": len(groups),
            "worlds": len(np.unique(groups)),
            "file": E.interval(merged["file"][0], groups),
        }
        for m in MODES:
            v = merged[m].mean(0)
            tab[m] = dict(score=E.interval(v, groups), gain=E.interval(v - merged["file"][0], groups))
        return tab
    allidx = groups >= 0
    _, one = np.unique(np.c_[groups, merged["ids"][0], merged["cut"][0]], axis=0, return_index=True)
    strict = merged["isolated"].all(0)
    for k in ("ids", "cut", "q"):
        assert np.array_equal(merged[k][0], merged[k][1])
    out = {}
    for group, rows in (("all", allidx), ("isolated", strict), ("one", one)):
        g = groups[rows]
        if not len(g):
            continue
        result = out[group] = dict(samples=len(g), worlds=len(np.unique(g)))
        ci = lambda diff: E.interval(diff.mean(0), g)
        for metric in ("object", "camera", "ray", "vector", "own"):
            if group != "all" and metric not in ("object", "camera"):
                continue
            get = lambda tag: merged[f"{tag}-{metric}"][:, rows]
            info = result[metric] = dict(file=ci(get("file")))
            for m in MODES:
                first = get(m + "-held")
                last = get(m + "-later")
                other = get(m + "-other")
                info[m] = dict(
                    held=ci(first),
                    later=ci(last),
                    change=ci(first - last),
                    vs_file=ci(get("file") - last),
                    vs_other=ci(other - last),
                    seed_change=(first - last).mean(1).tolist(),
                )
            for name, x, y in [
                ("carry", "carry-pairs", "fixed-pairs"),
                ("loss", "carry-pairs", "carry-now"),
                ("vs_old", "carry-pairs", "old"),
            ]:
                info[name] = ci(get(y + "-later") - get(x + "-later"))
    return out


def cameras(raw, g, dist, condition):
    # Hold the same two real observations per write. Dense indexing is only for CE.params.
    p = W.perceived(raw["pose"], g, condition)
    with patch.object(W, "TIMES", SCHEDULE):
        source = W.choose(p, dist)
        sign, features = W.all_features(raw, g, p, source, "estimated")
    expand = lambda a, k: np.repeat(a, 8, axis=k)
    return dict(
        pose=p, s=expand(source, 1), estimated=expand(sign, 2), estimated_fields=expand(features.numpy(), 1)
    )


def prepare():
    # Independent probe walks only, no FINAL. No survey file is used to score the shift itself.
    with patch.object(X, "GROUPS", FRESH):
        m = X.retina.grade.fetch("noisy_2401_2400").eval()
        for g in FRESH:
            X.images(g, m)
    with patch.object(Z, "OTHERS", FRESH):
        Z.prepare()


def stack(items):
    return {k: np.stack([x[k] for x in items]) for k in items[0]}


def report(tag):
    models = load()
    dist = W.reach()
    if tag == "verify":
        raw = E.sensor(10)
        trial = cameras(raw, 10, dist, "poor")
        for (mode, i), model in models.items():
            prefix(model, mode, trial, "estimated", i, True)
        return
    groups = {"dev": E.DEV, "transfer": Z.OTHERS, "switch": R.GROUPS, "fresh": FRESH}[tag]
    cases = (
        ("poor", "good_late")
        if tag == "switch"
        else (W.CONDITIONS if tag in ("dev", "transfer") else ("poor",))
    )
    show = tag in ("dev", "transfer")
    table = Z.Q.available(groups) if show else None
    tic = time.monotonic()
    records = defaultdict(list)
    cells = defaultdict(list)
    for g in groups:
        raw = E.sensor(g)
        for condition in cases:
            screens = []
            errors = []
            data = CE.supplied(g, condition) if tag != "fresh" else cameras(raw, g, dist, condition)
            for i in range(2):
                views = {m: prefix(models[m, i], m, data, "estimated", i) for m in MODES}
                if show:
                    screens.append(surfaces(g, views, table, raw, data))
                if condition in ("poor", "good_late"):
                    if tag == "switch":
                        rec = R.scene(g, i, raw, "estimated", data)
                        ids = "boundary"
                    else:
                        rec = Z.pairing(g, i, raw, data, None, "estimated")
                        ids = "cut"
                    res = score_rows(views, rec, data, raw, ids)
                    res.update({k: rec[k] for k in ("q", "maze", "s", "cut", "ids", "isolated")})
                    errors.append(res)
            if screens:
                cells[condition].append(stack(screens))
            if errors:
                records[condition].append(stack(errors))
            print(tag, g, condition, round(time.monotonic() - tic, 2), flush=True)
    doc = {
        "cells": {k: read_results(v, True) for k, v in cells.items()},
        "pairs": {k: read_results(v) for k, v in records.items()},
    }
    if tag == "switch":
        weak = records["poor"]
        late = records["good_late"]
        for x, y in zip(weak, late):
            for k in ("maze", "q", "s", "cut", "ids"):
                assert np.array_equal(x[k], y[k])
            for mode in MODES:
                for outcome in ("object", "camera"):
                    name = f"{mode}-held-{outcome}"
                    np.testing.assert_allclose(x[name], y[name], atol=2.0e-4, rtol=0.0)
        group = np.concatenate([item["maze"][0] for item in weak])
        assert len(group) == 988
        effect = {}
        for mode in MODES:
            for outcome in ("object", "camera", "own"):
                name = f"{mode}-later-{outcome}"
                z = np.concatenate([(x[name] - y[name]).mean(0) for x, y in zip(weak, late)])
                effect[name] = E.interval(z, group)
        doc["switch"] = effect
    if show:
        old = json.loads(
            (ROOT / ("landmarks_dev.json" if tag == "dev" else "landmarks_both.json")).read_text()
        )
        check = old["poor-estimated"]["all"]["persistent-linked"]["raw_change"][0]
        calc = doc["pairs"]["poor"]["all"]["object"]["old"]["change"][0]
        print("old", check, calc)
        assert abs(check - calc) < 0.0001
    for cond, d in doc["pairs"].items():
        print(
            tag,
            cond,
            d["all"]["samples"],
            "pairs",
            *[round(d["all"]["object"][k]["change"][0], 4) for k in MODES],
        )
    (ROOT / f"spatial_{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    with torch.no_grad():
        for task in sys.argv[1:]:
            if task == "prepare":
                prepare()
            else:
                report(task)
