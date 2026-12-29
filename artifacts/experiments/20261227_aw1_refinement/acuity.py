"""Does changing the same crop's resolution matter and via which input?"""

from pathlib import Path
import sys, json
import numpy as np
from decisions import estimate

H = Path(__file__).resolve().parent


def score(logits, act, which):
    # site, actor, branch, address, command
    y = logits.astype(float)
    z = y - y.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    decision = logp.argmax(-1)
    p = np.take_along_axis(logp, act[:, None, None, None, None], axis=-1)[..., 0]
    correct = (decision == act[:, None, None, None]).astype(float)
    truth = logp.argmax(-1)
    probs = which.astype(float)
    probs = probs / probs.sum(-1, keepdims=True)
    w = probs[:, None, :]
    avg = lambda x: (w * x).sum(-1)
    return dict(
        both=avg(p[:, :, 3] - p[:, :, 0]),
        posterior=avg(p[:, :, 1] - p[:, :, 0]),
        visual=avg(p[:, :, 2] - p[:, :, 0]),
        posterior_at_sharp=avg(p[:, :, 3] - p[:, :, 2]),
        visual_at_sharp=avg(p[:, :, 3] - p[:, :, 1]),
        overlap=avg((p[:, :, 1] - p[:, :, 0]) - (p[:, :, 3] - p[:, :, 2])),
        gain_accuracy=avg(correct[:, :, 3] - correct[:, :, 0]),
        changed=avg(truth[:, :, 3] != truth[:, :, 0]),
        address_change=1.0
        - np.sum(
            np.square(np.sum(w[:, :, :, None] * (truth[:, :, 3, :, None] == np.arange(17)), axis=2)), axis=-1
        ),
        oracle=p[:, :, 3].max(-1) - avg(p[:, :, 3]),
    )


def assemble(tag, n):
    chunks = []
    sources = set()
    worst = 0.0
    for i in range(n):
        base = H / "run" / tag
        file = f"{i:04d}.npz"
        with np.load(base / "evidence" / file) as x, np.load(base / "looks_dev" / file) as reference:
            assert str(x["id"]) == str(reference["uid"]) and str(x["model"]) == str(reference["model"])
            sources.add(str(x["model"]))
            v = x["scores"]
            names = tuple(x["arms"])
            assert names[:4] == ("packed", "carry", "split", "late")
            assert v.shape[1:] == (len(names), 4, 49, 17) and np.isfinite(v).all()
            np.testing.assert_array_equal(x["label"], reference["label"])
            np.testing.assert_array_equal(x["t"], reference["t"])
            worst = max(worst, float(x["gap"]))
            chunks.append(
                dict(
                    logits=v,
                    check=x["checks"],
                    label=x["label"],
                    paper=reference["logits"],
                    which=reference["predictive"],
                    id=np.full(len(v), i),
                    tick=x["t"],
                )
            )
    assert len(sources) == 1
    data = {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}
    store = {}
    for mode, pol in [("uniform", np.ones_like(data["which"])), ("predictive", data["which"])]:
        stats = score(data["logits"], data["label"], pol)
        if "early" in names:
            assert max(abs(z[:, -1]).max() for z in stats.values()) < 1.0e-5
        base = data["paper"][:, None, [1, 1, 0, 0]]
        old = score(base, data["label"], pol)
        stats["calibration"] = stats["both"] - old["both"]
        stats["calibration"][:, np.arange(len(names)) != 1] = 0.0
        store[mode] = stats
    control = dict(replay_max=worst, step_max=data["check"].max(0), step_mean=data["check"].mean(0))
    return names, store, control, {k: data[k] for k in ("id", "tick", "label")}


def run(tags, n):
    parts = []
    arms, ref = None, None
    diagnostics = {}
    for tag in tags:
        names, metrics, diag, panel = assemble(tag, n)
        diagnostics[tag] = diag
        if parts:
            assert names == arms
            for key in panel:
                np.testing.assert_array_equal(panel[key], ref[key])
        arms, ref = names, panel
        parts.append(metrics)
    results = dict(agents=tags, n=len(ref["id"]), worlds=n, checks=diagnostics)
    for mode in parts[0]:
        data = {k: np.mean([m[mode][k] for m in parts], 0) for k in parts[0][mode]}
        q = results[mode] = {}
        for ix, name in enumerate(arms):
            kept = [k for k in data if k != "calibration" or name == "carry"]
            q[name] = dict(zip(kept, estimate([data[k][:, ix] for k in kept], ref["id"])))
            if mode == "uniform":
                print(name, np.round(q[name]["both"], 6), np.round(q[name]["changed"], 4))
        for a, b in [(1, 0), (2, 3), (1, 2)]:
            key = arms[a] + "_minus_" + arms[b]
            metrics = ["both", "posterior", "visual", "gain_accuracy", "changed", "oracle"]
            q[key] = dict(zip(metrics, estimate([data[k][:, a] - data[k][:, b] for k in metrics], ref["id"])))
    dest = tags[0] if len(tags) == 1 else "pooled"
    (H / f"{dest}_acuity_{n}.json").write_text(
        json.dumps(results, indent=1, allow_nan=False, default=lambda r: r.tolist()) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1].split(","), int(sys.argv[2]))
