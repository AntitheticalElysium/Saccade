"""Does a recalled outcome's own earlier reward matter to the offer, above another INTERACT reward?"""

from .core import np, torch, restore, save, measure, write, log, OLD, sys, read
from .dataset import branch, dataset
from .sweep import SEEDS, rebuild, predict


PREFIX = "gpu_" if "--native" in sys.argv else ""


def challenge():
    z = restore(PREFIX + "rewards")
    edits = restore("cohorts")["plans"]
    sel = z["table"][:, -1] >= 0
    np.testing.assert_array_equal(edits, z["table"][sel])
    q = edits[:, 6]
    d = dataset("dev")
    plans = branch("dev", "old")
    exp = restore("ledger")["opportunity"][q]
    body = z["state"][sel]
    np.testing.assert_array_equal(plans["rows"][q, :2], edits[:, :2])
    actual = plans["total"][q].numpy()
    truth = exp[np.arange(len(q)), :, :, edits[:, 4]]
    alternative = exp[np.arange(len(q)), :, :, edits[:, 5]]
    supported = (truth[:, :, -1] >= 0.5) & (alternative.sum(-1) == 0) & (truth[:, :, :-1].sum(-1) == 0)
    unrelated = (truth.sum(-1) == 0) & (alternative.sum(-1) == 0)
    assert supported.any(1).all()
    age = OLD.data("dev_panel")["ages"][q]
    revalue = actual + (truth * (0.997 ** np.arange(5))).sum(2)
    counter = actual + (alternative * (0.997 ** np.arange(5))).sum(2)
    metadata = dict(
        edits=edits,
        specific=supported,
        same=revalue,
        other=counter,
        actual=actual,
        neutral=unrelated,
        age=age,
    )
    return d, plans, body, metadata


@torch.no_grad()
def assess(names):
    d, plans, body, h = challenge()
    ids = h["edits"][:, -1]
    repeat = np.tile(ids, 3)
    # Only the belief is switched. Older memory and current perception remain exactly recorded.
    z = {k: v[repeat] for k, v in d.items()}
    z["b"] = torch.tensor(body.transpose(1, 0, 2).copy().reshape(-1, 256))
    x = dict(plans=plans["plans"][repeat], index=torch.arange(len(repeat)))
    actual = abs(d["b"][ids].float().numpy() - body[:, 0])
    write(
        PREFIX + "binding_precision",
        dict(median=np.median(actual), rms=np.sqrt(np.mean(actual**2)), maximum=actual.max()),
    )
    for name in names:
        result = {}
        for s in SEEDS:
            net = rebuild(name, s, "old", "cpu")
            for control in ["full"] if name.startswith("sight") else ["full", "empty"]:
                score = predict(net, z, x, control)[0].numpy().reshape(3, len(ids), 8).transpose(1, 0, 2)
                result.setdefault(control, []).append(score)
        save(PREFIX + "bind_" + name, **{k: np.stack(v) for k, v in result.items()})
        log("binding", name)
    save(PREFIX + "bind_meta", **h)


def report(names):
    z = restore(PREFIX + "bind_meta")
    edits = z["edits"]
    ep, t = edits[:, :2].T
    y = z["same"]
    z["other"]
    value = z["actual"]
    which = z["specific"]
    moving = (y.max(1) - np.max(np.where(value >= value.max(1, keepdims=True) - 1e-6, y, -np.inf), 1)) > 0.2

    def mean(x, m):
        return (x * m).sum(-1) / np.maximum(m.sum(-1), 1)

    out = {}
    for name in names:
        source = restore(PREFIX + "bind_" + name)
        for tag, s in source.items():
            score = s.mean(0)
            specific = mean(score[:, 1], which)
            other = mean(score[:, 2], which)
            base = mean(score[:, 0], which)
            idx = np.arange(len(ep))
            a = s.argmax(-1)
            a0, a1, a2 = a[:, :, 0], a[:, :, 1], a[:, :, 2]
            key = name if tag == "full" else name + "_empty"
            neutral = z["neutral"]
            m = (z["age"] > 8) & which
            out[key] = dict(
                affected=measure(ep, specific, y=other),
                control=measure(ep, base, y=other),
                earlier=measure(ep, specific, t - edits[:, 2] > 96, other),
                archived=measure(ep, mean(score[:, 1], m), m.any(1), mean(score[:, 2], m)),
                contrast=measure(
                    ep, specific - other, neutral.any(1), mean(score[:, 1] - score[:, 2], neutral)
                ),
                choice=measure(ep, y[idx, a1].mean(0), moving, y[idx, a2].mean(0)),
                choice_intact=measure(ep, y[idx, a1].mean(0), moving, y[idx, a0].mean(0)),
                desired=measure(ep, mean(y - value, which)),
                desired_moving=measure(ep, y.max(1), moving),
                switches=measure(ep, (a1 != a2).mean(0)),
                intact=measure(ep, base),
            )
            log(key, out[key]["affected"], out[key]["choice"])
    write(PREFIX + "binding_choice", out)


if __name__ == "__main__":
    names = list(
        dict.fromkeys(["sight", "store", "new", "mean", "store:forecast", read("selection_old")["winner"]])
    )
    if "--report" not in sys.argv:
        assess(names)
    report(names)
