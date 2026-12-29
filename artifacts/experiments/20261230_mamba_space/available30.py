"""Change only the signed current comparison on previously selected later visits.
Uses the reference path as privileged diagnostic data, never as input to Saccade."""

import json, sys
import numpy as np
from score30_base import OLD, HERE, sha, write
import physical29 as J
from score29 import result
from reconsider29 import dot

PANELS = ("dev_poor", "probe_poor", "dev_good")
RUN = OLD / "run"


def evaluate(g, j, w, rec):
    i = w["case"]
    if not len(i):
        return None
    q, _, s, c, cut, real, *_ = J.items(g, j)
    q, s, c, cut, real = [v[i] for v in (q, s, c, cut, real)]
    ds = J.dates[s[:, 0]] - J.dates[s[:, 1]]
    p, h, mass, z, calendar, amp = [
        rec[k].astype(float)
        for k in ("pose", "field", "strength", "proposal", "clock", "weight")
    ]
    date = rec["selected"].astype(int)
    assert (date <= np.arange(len(p))[:, None]).all()
    truth, depth = J.raw(g)
    reference = truth[j]
    local = depth[j, s, c, None] * J.RAYS[c]

    def pair(frame):
        point = J.turn(frame[s, 2], local[..., :2]) + frame[s, :2]
        return point[:, 0] - point[:, 1]

    fixed = pair(p)
    v = J.norm(pair(reference))
    k = calendar[date] - calendar[:, None]
    exact = J.turn(
        (p[:, 2] - reference[:, 2])[:, None],
        reference[date, :2] - reference[:, None, :2],
    ) - (p[date, :2] - p[:, None, :2])
    # The teacher's proposal still faces the original confidence, gain, and all subsequent evidence.
    new = exact * mass[..., None]
    a, b = w["target"], w["other"]
    assert np.all(a.sum((1, 2)) == b.sum((1, 2))) and not (a & b).any()
    # Replacement and removal, with no access to either object's position inside the update.
    switches = np.concatenate(
        [np.zeros_like(a), a, b, np.zeros_like(a), np.zeros_like(a)]
    )
    ignore = np.concatenate([np.zeros_like(a)] * 3 + [a, b])
    left, right, d = np.tile(cut, 5), np.tile(q, 5), np.tile(ds, (5, 1))
    start = h[left]
    r = start.copy()

    def at(t):
        on = ((left <= t) & (t < right))[:, None] & ~ignore[:, t]
        obs = np.where(switches[:, t, :, None], new[t], z[t])
        return obs * on[..., None], on * mass[t]

    for t in range(cut.min(), q.max()):
        val, strength = at(t)
        residual = val - (k[t] @ r.transpose(0, 2, 1)) * strength[..., None]
        r += residual.transpose(0, 2, 1) @ (k[t] * (amp * amp))
    y = dot(r, d)
    now = d.copy()
    answer = np.zeros_like(y)
    for t in range(q.max() - 1, cut.min() - 1, -1):
        val, strength = at(t)
        scale = (now * (amp * amp)) @ k[t].T
        answer += (scale[..., None] * val).sum(1)
        now -= (scale * strength) @ k[t]
    gap = np.abs(y - (answer + dot(start, now))).max()
    raw, aid, control, removed, opposite = np.split(y, 5)
    exact_replay = np.abs(raw - dot(h[q], ds)).max()
    assert gap < 1.0e-8 and exact_replay < 0.0001
    options = dict(
        base=raw,
        linked=aid,
        other=control,
        held=dot(h[cut], ds),
        omit=removed,
        alternative=opposite,
    )
    scores = dict(strict=w["strict"], reverse=gap, native=exact_replay)
    for what, goal in (("centers", real), ("rays", v)):
        for k, r in options.items():
            scores[what + "_" + k] = abs(J.norm(fixed + r) - goal)
    return scores


def run(tag, panel):
    folder = RUN / "revisions" / tag / panel
    summary = json.loads((OLD / "separation_selection.json").read_text())
    panelinfo = summary["samples"][panel]
    assert sha(OLD / "physical29.py") == summary["physical"]
    rows = []
    hashes = {}
    for first in range(0, 96, 2):
        file = folder / f"{first}.npz"
        hashes[str(first)] = sha(file)
        with np.load(file) as f:
            src = json.loads(str(f["sig"]))
            assert (
                src["source"] == sha(OLD / "revision_tape.py") and src["panel"] == panel
            )
            vals = {k: f[k] for k in f.files}
        for n, (g, j) in enumerate(vals["rows"]):
            path = RUN / "linked_inputs" / f"{g}-{j}-{panel.split('_')[1]}.npz"
            assert src["items"][path.name] == sha(path) == panelinfo["files"][path.name]
            rec = {
                k: vals[k][n]
                for k in ("pose", "field", "strength", "selected", "proposal")
            }
            rec.update(clock=vals["clock"], weight=vals["weight"])
            with np.load(path) as read:
                y = evaluate(g, j, dict(read), rec)
            if y is not None:
                rows.append(y)
    out = dict(
        files=hashes,
        code=sha(__file__),
        count=sum(len(r["strict"]) for r in rows),
        reverse=max(r["reverse"] for r in rows),
        native=max(r["native"] for r in rows),
    )
    assert out["count"] == panelinfo["counts"][0]
    for mode in ("all", "strict"):
        each = out[mode] = {}

        def col(k):
            a = []
            for x in rows:
                z = x[k] if mode == "all" else x[k][x["strict"]]
                a.append([len(z), z.sum()])
            return np.asarray(a)

        for group in ("centers", "rays"):
            u = each[group] = {}
            for k, l in [
                ("base", "held"),
                ("base", "omit"),
                ("base", "alternative"),
                ("linked", "base"),
                ("linked", "held"),
                ("linked", "other"),
                ("other", "base"),
            ]:
                y, z = col(group + "_" + k), col(group + "_" + l)
                u[k + "-" + l] = result(y, z)
    print(
        panel,
        out["count"],
        np.round(out["all"]["centers"]["linked-held"]["difference"], 5),
        flush=True,
    )
    write("available_" + tag + "_" + panel, out)


if __name__ == "__main__":
    for p in PANELS:
        run("study-joint", p)
