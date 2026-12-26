"""Locations are alternatives within an observation. Resampling units are mazes."""

import sys, json, numpy as np
from pathlib import Path
from scipy.special import log_softmax

D = Path(__file__).resolve().parent
P = D.parent / "20261226_memory_review"
sys.path.insert(0, str(P))
from paired import estimate


def merge():
    paths = sorted((D / "run").glob("eye_*.npz"))
    rows = [dict(np.load(x)) for x in paths]
    d = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
    assert sorted(map(tuple, d["id"][:, :5])) == sorted(map(tuple, np.load(D / "run" / "sites.npy")))
    assert np.isfinite(d["command"]).all()
    return d


def groups(d):
    i, k, t, g, h, loc = d["id"].T
    ref = np.load(P / "maze_metadata.npz")
    cache = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"

    def flag(i, t, g, h):
        a, b = int(ref["g"][i]), int(ref["j"][i])
        with np.load(cache / f"raw-{a:05d}.npz") as w:
            pix = w[f"{b}_shown_pixels"]
        return (
            pix[t, g] + pix[t, h] == 0,
            pix[max(0, t - 64) : t + 1, [g, h]].sum() == 0,
            int(pix[t, g] >= 25) + int(pix[t, h] >= 25),
        )

    now, absent, n = np.array([flag(*v) for v in zip(i, t, g, h)]).T
    return {
        "redraw": k == 0,
        "visible": k == 1,
        "hidden": k == 2,
        "both_visible": (k == 1) & (n == 2),
        "redraw_no_pixels": (k == 0) & now.astype(bool),
        "hidden_strict": (k == 2) & absent.astype(bool),
    }


def emit(name, results):
    (D / f"{name}.json").write_text(json.dumps(results, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")


def scores(d):
    i, k, t, g, h, loc = d["id"].T
    labels = d["teach"].astype(int)
    assert np.all(labels[:, 0] != labels[:, 1])
    paired = {}
    prob = d["gaze"].astype(float)
    prob /= prob.sum(1, keepdims=True)

    def pick(logit, pairs):
        return np.stack([logit[np.arange(len(i)), a, b] for a, b in pairs], 1)

    def utility(x):
        return np.take_along_axis(log_softmax(x.astype(float), axis=-1), labels[:, :, None, None], axis=3)[..., 0]

    old = utility(d["guess"][:, :, None])
    z = d["command"]
    ref = pick(z, [(0, 0), (1, 1)])
    both = pick(z, [(1, 1), (0, 0)])
    early = pick(z, [(1, 0), (0, 1)])
    late = pick(z, [(0, 1), (1, 0)])
    prior = d["guess"].argmax(-1)
    a, b, c, o = [utility(q)[:, :, :49] for q in (ref, early, late, both)]
    pre = 0.5 * ((a - b) + (c - o))
    post = 0.5 * ((a - c) + (b - o))

    def mean(x):
        return x.mean((1, 2))

    full = ref.argmax(-1)
    cmd = full[:, :, :49]
    blurry = full[:, :, 49:]
    right = cmd == labels[:, :, None]
    swap = cmd == labels[:, ::-1, None]
    q = utility(ref)
    paired.update(
        dict(
            pre_alone=(prior == labels).mean(-1),
            pre_both=(prior == labels).all(-1).astype(float),
            pre_change=(prior[:, 0] != prior[:, 1]).astype(float),
            pre_delta=mean(old - utility(d["guess"][:, ::-1, None])),
            full=mean(right),
            full_both=right.all(1).mean(1),
            use_goal=mean(right * 1.0 - swap),
            final_change=(cmd[:, 0] != cmd[:, 1]).mean(1),
            corrected_vs_proposal=mean(a - old),
            pre_contribution=mean(pre),
            post_contribution=mean(post),
            total_goal=mean(a - o),
            cut_pre=mean(a - b),
            cut_post=mean(a - c),
            first_vector_distance=np.linalg.norm(d["initial"][:, 0] - d["initial"][:, 1], axis=-1)
            / np.linalg.norm(d["initial"][:, 0], axis=-1),
            acuity_logp=mean(q[:, :, :49] - q[:, :, 49:]),
            same_location_change=mean(cmd != blurry),
            max_action_changes=((cmd != cmd[:, :, :1]).any(-1)).mean(1),
            change_from_prior=mean(cmd != prior[:, :, None]),
            acuity_accuracy=mean(right * 1.0 - (blurry == labels[:, :, None])),
            uniform_a=mean(a),
            eye_minus_uniform=((a * prob[:, None]).sum(-1) - a.mean(-1)).mean(-1),
            eye_accuracy_gain=((right * prob[:, None]).sum(-1) - right.mean(-1)).mean(-1),
        )
    )
    for name, u in dict(imitation=a, accuracy=right.astype(float), outcome=d["reward"][:, :, :49].sum(-1)).items():
        free = u.max(-1).mean(1)
        joint = u.mean(1).max(-1)
        paired[name + "_uncued_room"] = joint - mean(u)
        paired[name + "_total_room"] = free - mean(u)
        paired[name + "_private_room"] = free - joint
        paired[name + "_different_peak"] = (u[:, 0].argmax(-1) != u[:, 1].argmax(-1)).astype(float)
        paired[name + "_eye_minus_uniform"] = ((u * prob[:, None]).sum(-1) - u.mean(-1)).mean(-1)
        ct = u - u.mean(-1, keepdims=True)
        paired[name + "_rank_similarity"] = (ct[:, 0] * ct[:, 1]).sum(-1) / np.maximum(
            1.0e-12, np.linalg.norm(ct, axis=-1).prod(-1)
        )
        paired[name + "_sd"] = u.std(-1).mean(-1)
    return paired


def report(d):
    panels = groups(d)
    q = scores(d)
    ids = d["id"][:, 0]
    out = dict(checks={k: [float(d[k].mean()), float(d[k].max())] for k in d if k.endswith("_error")})
    for name, z in panels.items():
        if z.sum() < 1:
            continue
        out[name] = dict(
            n=z.sum(), worlds=np.unique(ids[z]).size, **dict(zip(q, estimate(np.stack([x[z] for x in q.values()]), ids[z])))
        )
        print(
            name,
            z.sum(),
            out[name]["worlds"],
            {
                k: np.round(out[name][k][0], 5)
                for k in [
                    "pre_both",
                    "full_both",
                    "final_change",
                    "pre_contribution",
                    "post_contribution",
                    "imitation_private_room",
                    "imitation_total_room",
                    "acuity_logp",
                ]
            },
        )
    emit("eye", out)


if __name__ == "__main__":
    report(merge())
