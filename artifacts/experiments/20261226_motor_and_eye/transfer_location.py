"""Opportunity and sensitivity tests. Every oracle receives the true label, never a policy input."""

import numpy as np
from scipy.special import log_softmax
from eye_scores import merge, groups, emit, estimate


def center(x):
    w = x - x.mean(-1, keepdims=True)
    return w - w.mean(-2, keepdims=True)


def ratio(delta, signal):
    norm = lambda x: (x * x).mean((-2, -1))
    return norm(delta) / norm(signal).clip(min=1.0e-20)


def study(z):
    labels = z["teach"].astype(int)
    ids = z["id"][:, 0]
    raw = z["command"].astype(float)
    sharp = raw[:, [0, 1], [0, 1], :49]
    blurred = raw[:, [0, 1], [0, 1], 49:]
    correct = labels[:, :, None, None]
    read = lambda x: np.take_along_axis(x, correct, axis=-1)[..., 0]
    ref = read(log_softmax(sharp, axis=-1))
    pre = z["guess"].argmax(-1)
    pos = center(sharp)
    soft = center(blurred)
    hold = []
    for i in sorted(set(ids)):
        idx = ids != i
        hold.append((i, pos[idx].mean((0, 1))))
    avg = np.stack([dict(hold)[j] for j in ids])[:, None].repeat(2, 1)

    def corr(a, b):
        r = a.reshape(len(a), 2, -1)
        s = b.reshape(len(b), 2, -1)
        return (r * s).sum(-1) / np.sqrt((r * r).sum(-1) * (s * s).sum(-1)).clip(min=1e-10)

    effect = pos - pos.mean(1, keepdims=True)
    sharp_bonus = pos - soft
    changes = dict(
        goal_interaction_share=(effect**2).sum((1, 2, 3)) / (pos**2).sum((1, 2, 3)).clip(min=1e-20),
        same_action_correlation=corr(pos, pos[:, ::-1]).mean(1),
        blur_correlation=corr(pos, soft).mean(1),
        other_mazes_correlation=corr(pos, avg).mean(1),
        fine_difference_over_total=np.sqrt(ratio(sharp_bonus, pos)).mean(1),
    )
    candidates = {
        "oracle": ref,
        "coarse_oracle": read(log_softmax(blurred, axis=-1)),
        "other_goal_same_label": read(log_softmax(sharp[:, ::-1], axis=-1)),
        "same_prediction": read(log_softmax(sharp.mean(1, keepdims=True).repeat(2, axis=1), axis=-1)),
        "other_mazes": read(avg),
        "self_confidence": np.take_along_axis(log_softmax(sharp, axis=-1), pre[:, :, None, None], axis=-1)[..., 0],
        "blind_follow_plan": np.take_along_axis(avg, pre[:, :, None, None], axis=-1)[..., 0],
    }
    acc = sharp.argmax(-1) == labels[:, :, None]
    for label, policy in candidates.items():
        best = policy.argmax(-1)
        for kind, y in [("nats", ref), ("accuracy", acc.astype(float))]:
            gain = np.take_along_axis(y, best[..., None], axis=-1)[..., 0] - y.mean(-1)
            changes[label + "_" + kind] = gain.mean(-1)
    out = {}
    for tag, sel in groups(z).items():
        if not np.any(sel):
            continue
        val = np.stack([q[sel] for q in changes.values()])
        out[tag] = dict(n=int(sel.sum()), **dict(zip(changes, estimate(val, ids[sel]))))
    return out


if __name__ == "__main__":
    out = study(merge())
    emit("location", out)
    for k, v in out["redraw"].items():
        print(k, np.round(v, 5))
