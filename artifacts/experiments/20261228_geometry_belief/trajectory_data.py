"""Training data for causal interpretation of evidence. No absolute pose, semantics or judge.
An altered motion stream files old observations. The recorded increments are the relative-motion teacher.
"""

import numpy as np, torch, time, sys
from survey import turn, OUT
import binding as B, carrier as C, walk_data as W
from walk_data import E, RUN, TIMES, SIGNALS, CONDITIONS
import walk
from unittest.mock import patch

BASE = OUT / "motion"
MOMENT = np.arange(129, 993, 8)
FOLLOW = MOMENT + 8
SNAP = np.r_[129, FOLLOW]
R = 12


def teach(clean, perceived, candidates, g):
    # For each prediction, sample arbitrary earlier records. Half sampled broadly, half
    # sampled from records near in the DAMAGED frame. Same outcome loss for them all.
    q = FOLLOW
    n = len(perceived)
    rng = np.random.default_rng([5933, g])
    tests = []
    for i, row in enumerate(perceived):
        m = rng.uniform(size=(len(q), R // 2)) * (q[:, None] - 64)
        d = ((row[q, None, :2] - row[None, :, :2]) ** 2).sum(-1)
        valid = q[:, None] - np.arange(len(row)) >= 65
        # Sample without replacement in a broad neighborhood at the scale of the view.
        cost = np.where(valid, d / 18 - rng.gumbel(size=d.shape), np.inf)
        local = np.argpartition(cost, R // 2, axis=-1)[:, : R // 2]
        tests.append(np.concatenate([m.astype("int64"), local], -1))
    ids = np.stack(tests)
    assert ids.shape == (n, len(q), R)
    assert (q[None, :, None] - ids >= 65).all()
    j = np.arange(n)[:, None, None]
    # Desired displacement in the gauge chosen by the agent, not a global target.
    diff = clean[j, ids, :2] - clean[:, q][:, :, None, :2]
    new = turn((perceived[:, q, 2] - clean[:, q, 2])[:, :, None], diff)
    delta = new + perceived[:, q][:, :, None, :2] - perceived[j, ids, :2]
    return ids, delta


def pack(g, p, kind, dist):
    est = W.perceived(p["pose"], g, kind)
    with patch.object(W, "TIMES", MOMENT):
        sources = W.choose(est, dist)
        message = []
        feature = []
        for source in W.SIGNALS:
            z, q = W.all_features(p, g, est, sources, source)
            message.append(z)
            feature.append(q.numpy())
    ask, y = teach(p["pose"], est, sources, g)
    if kind == "clean":
        assert abs(y).max() < 0.0001
    rel = est[np.arange(len(est))[:, None, None], sources]
    old = rel[..., :2] - est[:, MOMENT][:, :, None, :2]
    theta = rel[..., 2] - est[:, MOMENT][:, :, None, 2]
    loc = turn(-est[:, MOMENT][:, :, None, 2], old)
    age = np.log1p(MOMENT[None, :, None] - sources)
    extras = np.stack([loc[..., 0] / 3, loc[..., 1] / 3, np.sin(theta), np.cos(theta), age / 6], -1)
    return dict(
        old=sources,
        question=ask,
        y=y,
        delta=np.stack(message, 2).transpose(1, 0, 2, 3, 4, 5),
        feat=np.stack(feature, 1),
        extra=extras.astype("float32"),
    )


def static(pops, gains, cue):
    return dict(
        native=pops[:, :, SNAP].permute(1, 0, 2, 3, 4, 5).contiguous(),
        rho=gains[:, 129:993].reshape(24, len(MOMENT), 8, 4).prod(2),
        cue=cue,
    )


def run():
    BASE.mkdir(exist_ok=True)
    net, _, _ = B.network(2)
    methods = [W.variant(("delta", k)) for k in E.SEEDS]
    tic = time.monotonic()
    dist = W.reach()
    for g in [*E.FIT, *E.EARLY]:
        path = BASE / f"train{g}.pt"
        if path.exists():
            continue
        pop, fade = W.project(net, g, methods)
        st = static(pop, fade, W.keys(g))
        del pop, fade
        p = E.sensor(g)
        parts = [pack(g, p, kind, dist) for kind in CONDITIONS]
        fields = {k: torch.from_numpy(np.stack([v[k] for v in parts], 1)) for k in parts[0]}
        assert fields["delta"].shape == (24, 3, 2, 2, 108, 2, 2)
        assert fields["feat"].shape == (24, 3, 2, 108, 2, 84)
        assert st["native"].shape == (24, 2, 109, 4, 2, 24)
        torch.save(dict(**st, **fields), path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
        print(g, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
