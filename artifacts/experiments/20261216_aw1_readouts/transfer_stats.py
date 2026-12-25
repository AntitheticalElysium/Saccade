"""Paired checks across forecast sources, each given precisely the same game and command."""

from .common import C, archive, measure, np, dump, log
from .evaluate import rawcode, cls
import sys


def real():
    z = archive("exposure")
    raw = archive("fork_motion")
    p = np.load(C.OUT / "engine.npz")
    y = z["y"]
    ep = z["ep"]
    code = rawcode()
    delta = p["delta"][:, 1:5]
    np.testing.assert_array_equal(cls(delta, code), y)
    t = p["choices"][:, 1]
    move = delta.any(-1)
    active = move.any(1) & ~move.all(1)
    stay = (code == 0).all(1).argmax()

    def values(q):
        prob = np.take_along_axis(q, y[None, ..., None], -1)[..., 0]
        chosen = q[..., stay].argmin(-1)
        return dict(
            mode=(q.argmax(-1) == y).mean(0),
            mass=prob.mean(0),
            nll=-np.log(prob.clip(1e-12)).mean(0),
            choose_open=move[np.arange(len(ep)), chosen].mean(0),
            four=(q.argmax(-1) == y).all(-1).mean(0),
        )

    scores = {k: values(z[k]) for k in z if z[k].ndim == 4}
    scores["prior"] = values(raw["historical"][:, :, 1:5])
    for k in ("belief", "post", "joint", "world_empty", "world_foreign"):
        scores[k] = values(raw[k][:, :, 1:5])
    masks = dict(
        overall=np.ones_like(y, bool),
        blocked=~move,
        moved=move,
        dim=(z["light"] < 0.5)[:, None],
        dark=(z["light"] <= 0.2)[:, None],
        lit=(z["light"] >= 0.5)[:, None],
        late_lit=((z["light"] >= 0.5) & (t >= 128))[:, None],
        alternative=(p["choices"][:, 2, None] != np.arange(1, 5)),
    )
    result = {}
    for k, v in scores.items():
        out = {}
        for tag, u in v.items():
            if u.ndim == 1:
                out[tag] = measure(ep, u, active if tag == "choose_open" else None, scores["prior"][tag])
            else:
                out[tag] = {n: measure(ep, u, m, scores["prior"][tag]) for n, m in masks.items()}
        result[k] = out
    q = scores["world_half"]
    result["contrasts"] = {
        k: {s: measure(ep, q[s], None, scores[k][s]) for s in ("mass", "mode", "nll")}
        for k in ["world_early", "world_late", "retina_half"]
    }
    dump("transfer", result)
    log(result["world_half"]["mass"]["overall"])


def paths():
    a = archive("paths")
    b = archive("mixed_paths")
    ep = a["ep"]
    truth = a["truth"]
    q = np.load(C.OLD / "stochastic.npz")
    ref = q["step"][:, 1:]
    chosen = (a["action"] > 0) & (a["action"] <= 4)

    def live(v):
        return (v.cumsum(-1) - v.astype(int)) == 0

    supported = live((ref != truth[:, None]).any(-1)) & live(q["end"][:, 1:])
    n = supported.sum(1)
    freq = ((cls(ref, a["code"][0])[..., None] == np.arange(5)) & supported[..., None]).sum(1) / n.clip(1)[
        ..., None
    ]
    rows = {}
    original = {}
    for k, d in [("early", a), ("mixed", b)]:
        for item in ["ep", "origin", "truth", "historical_step", "historical_mean", "historical_camera"]:
            np.testing.assert_array_equal(a[item], d[item])
        arms = C.read(
            C.HERE.parent
            / "20261216_aw1_readouts"
            / ("selection.json" if k == "early" else "mixed_selection.json")
        )["arms"]
        anchor = (
            live((d["historical_step"] != truth).any(-1)) & live(d["historical_death"]) & chosen & (n >= 32)
        )
        for i, name in enumerate(arms):
            if i == 0 and k == "mixed":
                continue
            tag = k + "_" + name if i else name
            path = d[name + "_step"]
            alive = live(d[name + "_death"])
            diff = (path != truth).any(-1)
            pos = (path - truth).cumsum(1)
            supported_step = ((path[:, None] == ref).all(-1) & supported).any(1)
            start = live(diff) & alive
            first = diff & start
            prob = d["historical_logs"][:, :, i].astype(float)
            confidence = np.exp(prob).max(2)
            brier = ((np.exp(prob) - freq) ** 2).sum(2)
            err = -np.sum(freq * np.maximum(prob, -28), 2)
            original[tag] = dict(
                start=anchor[:, 0],
                alive=alive,
                exact=(~diff).all(1),
                first_ok=~diff[:, 0],
                all_alive=~first.any(1),
                unsupported=(first & ~supported_step).any(1),
                pose=(pos[:, -1] == 0).all(1),
                camera=d[name + "_camera"].mean(1),
                ground=d[name + "_ground"].mean(1),
                error=d[name + "_return_error"],
                fixed_brier=brier,
                fixed_nll=err,
                matched=(np.exp(prob) * freq).sum(-1),
                late_ground=d[name + "_ground"][:, -5:].mean(1),
            )
            sel = anchor & (confidence > 0.99)
            expected = np.take_along_axis(freq, prob.argmax(-1)[..., None], -1)[..., 0]
            rows[tag] = dict(
                exact_over_99=measure(ep, expected, sel),
                high=measure(ep, confidence > 0.99, anchor),
                realized_support=int((first & ~supported_step).sum()),
                first_misses=int(first.sum()),
                n_danger=int(d[name + "_death"].any(-1).sum()),
            )
    for k in ["early_world", "mixed_world", "mixed_retina"]:
        for v in [v for v in ["historical", "early_world", "mixed_retina"] if v != k]:
            rows[k][v] = {
                s: measure(
                    ep, p, anchor if s in ("fixed_brier", "fixed_nll", "matched") else None, original[v][s]
                )
                for s, p in original[k].items()
                if s not in ("start", "alive")
            }
    dump("trajectory_pairs", rows)
    log(rows["mixed_world"]["historical"]["pose"], rows["mixed_world"]["historical"]["fixed_nll"])


if __name__ == "__main__":
    if "--dream" in sys.argv:
        paths()
    else:
        real()
