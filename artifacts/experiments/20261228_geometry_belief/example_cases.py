"""Recalculate selected, real trajectories of an interpreted ray. Render return-camera coordinates only.
For illustration choose readable cases in the development cohort. Never use them to pick a model.
"""

from pathlib import Path
import json, sys
import numpy as np
import torch
import confidence as L
import trust as T
import walk_data as W
import confidence_eval as CE
from walk_data import E, TIMES, turn, addresses, RAY, RUN
from survey import OUT

HOME = Path(__file__).parent


@torch.no_grad()
def samples(g, kind):
    source = "estimated"
    truth = E.sensor(g)
    net = L.restore("time", 120)[0]
    tag = T.selected()["120"]
    pop, steps = CE.static(RUN / f"population{g}.npz")
    data = CE.supplied(g, kind)
    stamps = TIMES[::8]
    p = CE.params(net, data, source, 0, stamps)
    h = CE.sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (pop[0], steps))
    history = T.trace(h[:, stamps], *p[2:])
    rows = W.old_queries()
    use = (rows[:, 0] == g) & (rows[:, 4] >= 220)
    j, s, cell, t, c = rows[use, 1:].T
    xy = data["pose"]
    fv = RAY[cell] * truth[source][j, s, cell, None]
    origin = xy[j, s, :2] + turn(xy[j, s, 2], fv[:, :2])
    camera = xy[j, t]

    def project(x):
        u, v, d = addresses.uvs(x, fv[:, 2], camera)
        return np.stack([u, v], -1)

    proj = project(origin)
    base = p[0][j, s]
    track = []
    raw = []
    strength = []
    for i in range(-64, 1):
        view = h[j, t + i]
        now = (view @ base[:, :, None]).squeeze(-1)
        win = (t + i - 130) // 8
        x = T.features(history[j, win], now, view)
        gate = T.readout(x, tag)["selected"]
        raw.append(project(origin + now.numpy()))
        track.append(project(origin + now.numpy() * gate.numpy()[:, None]))
        strength.append(gate.numpy())
    u, corr, alpha = np.stack(raw, 1), np.stack(track, 1), np.stack(strength, 1)
    target = np.stack([c % 9, c // 9], 1)
    hit = lambda a: (np.floor(a) == target).all(-1)
    length = lambda xy: np.linalg.norm(xy, axis=-1)
    center = target + 0.5
    original = hit(proj)
    at_first = hit(corr[:, 0])
    at_end = hit(corr[:, -1])
    engaged = hit(u[:, -1])
    inside = ((corr > 0.18) & (corr < 8.82)).all((1, 2)) & ((proj > 0.18) & (proj < 8.82)).all(-1)
    no_touch = ~(
        ((data["s"][j, ::8] == s[:, None, None]).any(-1))
        & (t[:, None] > stamps[None])
        & (t[:, None] - 64 <= stamps[None])
    ).any(-1)
    if kind == "poor":
        cases = {"recovered": ~original & ~at_first & at_end, "lost": original & at_first & ~at_end}
    else:
        cases = {"protected": original & at_end & ~engaged}
    for label, qualified in cases.items():
        good = inside & qualified & no_touch
        if not good.any():
            continue
        # Visibility constraints for the drawing only. Prefer a clear move across cell centers and a nearby filed marker.
        if label == "protected":
            weight = length(proj - u[:, -1]) - 0.4 * length(proj - center)
            weight[~((u > 0.18) & (u < 8.82)).all((1, 2))] = -50.0
        else:
            alpha_marker = 0.3 * length(corr[:, 0] - proj)
            travel = length(np.diff(corr, axis=1)).sum(1)
            weight = (
                length(corr[:, -1] - proj)
                - alpha_marker
                - 0.03 * travel
                - 0.7 * length((proj if label == "lost" else corr[:, -1]) - center)
            )
        if label == "protected":
            weight -= alpha[:, -1] * 2
        for a in np.where(good)[0]:
            score = weight[a] - 1.8 * max(0, weight[a] - 2.0)
            yield dict(
                name=label,
                screening_score=float(score),
                source=[int(g), int(j[a])],
                condition=kind,
                filed_at=int(s[a]),
                return_at=int(t[a]),
                age=int(t[a] - s[a]),
                target=int(c[a]),
                source_cell=int(cell[a]),
                base=proj[a].round(4).astype(float).tolist(),
                interpreted=corr[a].round(4).astype(float).tolist(),
                ungated=u[a].round(4).astype(float).tolist(),
                weight=alpha[a].round(4).astype(float).tolist(),
                rgb=truth["rgb"][j[a], t[a]].astype(int).tolist(),
                observed_range=truth["correct"][j[a], t[a]].astype(float).round(2).tolist(),
            )


def main():
    chosen = {}
    counts = {}
    for g in E.DEV:
        for condition in ("poor", "clean"):
            for a in samples(g, condition):
                lab = a["name"]
                counts[lab] = counts.get(lab, 0) + 1
                if lab not in chosen or chosen[lab]["screening_score"] < a["screening_score"]:
                    chosen[lab] = a
    print(counts)
    doc = {}
    for k, r in chosen.items():
        # Reduce decimal strings without rounding any answer across a boundary.
        r = json.loads(json.dumps(r), parse_float=lambda z: round(float(z), 4))
        doc[k] = r
        print(
            k,
            r["source"],
            r["return_at"],
            r["target"],
            r["base"],
            r["interpreted"][0],
            r["interpreted"][-1],
            r["ungated"][-1],
            r["weight"][-1],
            flush=True,
        )
    (HOME / "examples.json").write_text(
        json.dumps(dict(examples=doc, eligible=counts), separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
